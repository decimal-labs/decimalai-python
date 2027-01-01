"""OpenTelemetry SpanExporter for DecimalAI.

Routes OTEL spans from any OTEL-native framework (CrewAI, AutoGen, Haystack,
Semantic Kernel, Google ADK, etc.) into the DecimalAI backend.

Simple path (global, 3 lines)::

    import decimalai
    decimalai.init()

    from decimalai.otel import instrument
    instrument()  # all OTEL-instrumented calls are now traced

Manual path (custom TracerProvider)::

    from decimalai.otel import DecimalSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(DecimalSpanExporter()))
    trace_api.set_tracer_provider(provider)
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import json
import logging
import os
import re
import threading
from collections import OrderedDict, defaultdict
from datetime import datetime, timedelta, timezone
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)
from uuid import UUID, uuid4

from ._session_ids import session_id_of
from ._skill_witness import copy_delivered_versions, merge_delivered_versions
from ._usage import split_cached_input
from .schema.common import FinishReason, SourceType, SpanType, Status, source_of_a_run
from .schema.manifest import (
    OWN_TOOLS,
    ManifestTracker,
    add_tools,
    known_agent,
    tools_offered,
)
from .schema.trace import (
    FINAL_OUTPUT_MAX_CHARS,
    LlmCallRecord,
    RunTrace,
    ToolCallRecord,
    TraceSpan,
)

logger = logging.getLogger("decimalai.otel")

# ── GenAI Semantic Convention attribute keys ──────────────────
# https://opentelemetry.io/docs/specs/semconv/gen-ai/

_GENAI_SYSTEM = "gen_ai.system"
_GENAI_MODEL = "gen_ai.request.model"
_GENAI_TEMPERATURE = "gen_ai.request.temperature"
_GENAI_MAX_TOKENS = "gen_ai.request.max_tokens"
_GENAI_TOP_P = "gen_ai.request.top_p"
_GENAI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
_GENAI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
_GENAI_FINISH_REASON = "gen_ai.response.finish_reasons"

# Fallback attribute keys used by some frameworks. `llm.model_name` is the
# OpenInference convention (Arize Phoenix instrumentations — CrewAI, LlamaIndex,
# etc.); without it those spans carry no model and never become LLM calls.
_ALT_MODEL_KEYS = ("llm.request.model", "llm.model", "llm.model_name", "model")
#: The model a call asked for, kept by `_AgentNameStamper` when the call begins. OpenInference's
#: Gemini instrumentor writes the build that answered over it.
_DECIMAL_ASKED_MODEL = "decimal.asked_model"
#: On a trace's first span: the `decimalai.start_trace()` it was started inside.
_DECIMAL_ENCLOSING_TRACE = "decimal.enclosing_trace_id"
# `gen_ai.provider.name` is what current GenAI semconv calls the provider
# (`gen_ai.system` is the older spelling); AG2 emits only the new one, so
# without it every AG2 span fell through to guessing from the model id.
_ALT_PROVIDER_KEYS = (
    "gen_ai.provider.name", "llm.system", "llm.provider", "ai.provider",
)
_ALT_INPUT_TOKEN_KEYS = ("llm.usage.prompt_tokens", "llm.token_count.prompt")
# OpenInference reports the finish reason under its OWN key, not the OTel
# semantic-convention one. Reading only `gen_ai.response.finish_reasons` meant
# every OpenInference-instrumented call (CrewAI, raw OpenAI, raw Anthropic) fell
# through to the STOP default — so a span that plainly said
# `llm.finish_reason = tool_calls` produced a record claiming the model stopped
# normally. A default that contradicts its own source is worse than an absent
# value: downstream it is indistinguishable from a real observation.
#: Key suffixes that describe content rather than being it. Checked as an
#: endswith() so `input.value` and `gen_ai.tool.call.arguments` still match.
_NON_CONTENT_KEY_SUFFIXES = (
    ".mime_type", ".type", ".encoding", ".format", ".content_type",
)

_ALT_FINISH_REASON_KEYS = (
    "llm.finish_reason",
    "llm.response.finish_reason",
    "finish_reason",
)
_ALT_OUTPUT_TOKEN_KEYS = (
    "llm.usage.completion_tokens",
    "llm.token_count.completion",
)

# ── Prompt-cache token attributes ────────────────────────────────────────
# This exporter is the path RAW provider SDK calls take
# (`decimalai.providers.instrument()` enables the OpenInference instrumentors
# and routes their spans here), so it is where an un-adapted OpenAI or
# Anthropic call's cache behaviour becomes visible — or silently does not.
#
# Two families of spelling, checked in that order:
#   OpenInference (Arize) — what the provider instrumentors actually emit
#     today; `cache_write` is Anthropic's cache CREATION, not a second read.
#   GenAI semconv — what OTel-native instrumentations emit
#     (`gen_ai.usage.cache_read.input_tokens` is the current spelling, and
#     Pydantic AI's).
#
# LlmCallRecord keeps each provider's own convention:
#   Anthropic — the cache counts are additional to `input_tokens`, which is
#               the uncached remainder
#   OpenAI    — `cached_tokens` is a SUBSET of `prompt_tokens`
# so a provider-blind sum double-counts OpenAI. The spans themselves put the
# cache INSIDE the prompt count for both (OpenInference's anthropic
# instrumentor adds it in; semconv defines it as part of input_tokens), so a
# Claude call's input comes out of `split_cached_input`, by the model's name:
# a Claude call through a router or Bedrock names another provider.
_CACHE_READ_TOKEN_KEYS = (
    "llm.token_count.prompt_details.cache_read",
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cache_read_input_tokens",
    "gen_ai.usage.cached_input_tokens",
)
_CACHE_CREATION_TOKEN_KEYS = (
    "llm.token_count.prompt_details.cache_write",
    "gen_ai.usage.cache_creation.input_tokens",
    "gen_ai.usage.cache_creation_input_tokens",
)

# gen_ai.operation.name values that are never themselves an LLM request.
# Agent frameworks (AG2 among them) stamp gen_ai.request.model onto their
# agent/conversation/tool spans as metadata; without this gate each such
# span would become a phantom LlmCallRecord.
_NON_LLM_OPERATIONS = frozenset(
    {"invoke_agent", "create_agent", "conversation", "execute_tool"}
)

# Version label for the manifest a run registers when it observed no model, no
# tool and no prompt. See _ManifestRegistry for why it is labelled rather than
# left to the backend's v1/v2/v3 auto-increment.
_UNDECLARED_LABEL = "undeclared"

# The span attribute that names the agent a span belongs to. Callers may set it
# themselves on any span; :class:`_AgentNameStamper` sets it automatically from
# the agent active in the current context. The older
# ``decimalai.integrations.otel`` exporter has always honoured this key — this
# one did not, so a user who followed that documented escape hatch got their
# name silently dropped.
_DECIMAL_AGENT_NAME = "decimal.agent_name"


def _model_recovery_attributes(span: Any) -> Dict[str, Any]:
    """Carry our bounded, content-free recovery events through the wire schema.

    Other OTel events may contain prompts or arbitrary exception bodies. Only
    these explicit recovery fields belong in the exported span attributes.
    """
    attempts = []
    for event in getattr(span, "events", ()) or ():
        if event.name != "decimalai.model_request":
            continue
        fields = event.attributes or {}
        attempts.append({k: fields[k] for k in ("attempt", "outcome", "failure_kind") if k in fields})
    return {"decimalai.model_requests": attempts} if attempts else {}


#: The run record an agent config sets on the span that is current when
#: it composes a run (see ``decimalai._agent._prompt_attributes``). Content-free
#: by construction: an agent name, a prompt version and hash, variable NAMES
#: (never their values) and why skills were unavailable. Carried through as-is;
#: every other attribute stays behind, as for the recovery events above.
_DECIMAL_RECORD_ATTRIBUTES = (
    "decimal.agent",
    "decimal.prompt.source",
    "decimal.prompt.version",
    "decimal.prompt.content_hash",
    "decimal.prompt.variables",
    "decimal.skills.unavailable",
)


def _decimal_record_attributes(span: Any) -> Dict[str, Any]:
    """The span's DecimalAI run-record attributes, for the exported span."""
    attrs = getattr(span, "attributes", None) or {}
    record: Dict[str, Any] = {}
    for key in _DECIMAL_RECORD_ATTRIBUTES:
        if key in attrs:
            value = attrs[key]
            record[key] = list(value) if isinstance(value, tuple) else value
    return record


def _exported_attributes(span: Any) -> Dict[str, Any]:
    """What of an OTel span's own attributes reaches the DecimalAI span."""
    return {**_model_recovery_attributes(span), **_decimal_record_attributes(span)}

# The agent whose run is executing in THIS context (thread, or asyncio task
# descended from it). A ContextVar rather than a module global on purpose: eight
# concurrent runs of eight different agents in one process each need their own
# answer, and a plain global would hand all eight whichever name was written
# last. Unset outside any instrumented context, in which case the exporter falls
# back to the name it was constructed with — the old behaviour, unchanged for
# the single-agent process that is the common case.
_active_agent_name: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "decimalai_otel_active_agent", default=None
)


# ── Skill rail ────────────────────────────────────────────────
# What the router decided for a run, held until that run's trace is assembled.
#
# Keyed by the run's OTel **trace_id**, not by a ContextVar and not by the
# exporter instance. Both alternatives were rejected for reasons that have
# already bitten this codebase:
#
#   * a ContextVar cannot be read at export time — under BatchSpanProcessor the
#     trace is assembled on a worker thread that never saw the caller's context,
#     so the read returns None and the rail silently empties;
#   * the router's own clear-on-read rails (`consume_offered_names()` et al) are
#     process-global, so under eight concurrent lanes the first trace to send
#     takes everyone's names and lanes two through eight get `[]`.
#
# The trace_id is the one identifier that is both readable on the calling thread
# at routing time and carried on the span at export time, so it is the join key.
#
# Module level, not an exporter attribute: a process can hold two
# DecimalSpanExporters (a `providers` pipeline plus `otel.instrument()`), and an
# instance-owned store would strand every entry written while the other one was
# the live exporter.
_SKILL_RAIL_MAX = 256
_skill_rails: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
_skill_rails_lock = threading.Lock()


def current_run_key() -> Optional[int]:
    """The live OTel trace_id, or None when there is no run to attribute to.

    None is a real answer, not a failure: it means nothing has declared a run
    boundary here (no ``agent_run``, tracing off, an invalid span context). The
    caller must then DROP its metadata rather than guess an owner — see
    :func:`record_skill_rail`.
    """
    try:
        from opentelemetry import trace as trace_api
    except ImportError:
        return None
    try:
        span_ctx = trace_api.get_current_span().get_span_context()
    except Exception:
        return None
    if not getattr(span_ctx, "is_valid", False):
        return None
    tid = getattr(span_ctx, "trace_id", 0)
    return tid or None


def record_skill_rail(
    *,
    routing_id: Optional[str] = None,
    offered: Optional[Sequence[str]] = None,
    delivered: Optional[Sequence[str]] = None,
    delivered_versions: Optional[Sequence[Dict[str, str]]] = None,
    loaded: Optional[Sequence[str]] = None,
    loaded_hashes: Optional[Mapping[str, Optional[str]]] = None,
    prompt_text: Optional[str] = None,
) -> bool:
    """Attribute one routing/loading fact to the run whose trace is live NOW.

    Args:
        routing_id: the ``rt_…`` id the platform minted for this decision.
            FIRST write wins for a run — the first decision is the one the run
            is attributed to, and a later turn must not overwrite it.
        offered: names whose menu row was put in the prompt.
        delivered: names whose BODY was put in the prompt.
        delivered_versions: exact body-response witnesses for delivered or
            loaded names, including an optional served skill/version UUID pair.
        loaded: names whose body reached the model as a tool result.
        loaded_hashes: ``name -> content_hash`` for those bodies, so the
            activation resolves to the skill VERSION the model actually read
            instead of reporting ``skill_hash: null``. Advisory and optional —
            a caller that passes nothing gets exactly the previous behaviour.
            Names outside ``loaded`` are ignored, and a name recorded twice with
            two different digests degrades to ``None``: one rail can name only
            one version, and a gap is cheaper than a wrong version (NULL already
            means "no known hash" everywhere downstream, while a wrong hash
            resolves to a real, wrong row).
        prompt_text: the text that was actually injected. When given, ``offered``
            and ``delivered`` are filtered down to names that genuinely appear
            in it — the router derives its offered list and its prompt fragment
            from two different keys of one payload and nothing cross-checks
            them, so recording the claim unfiltered would import that gap into
            the trace. A dropped name is logged at WARNING, by name.

    Returns:
        True when the fact was attributed to a run, False when there was no run
        to attribute it to and it was therefore dropped. A caller that gets
        False must not retry against some other slot.
    """
    key = current_run_key()
    if key is None:
        return False

    def _kept(names: Optional[Sequence[str]], kind: str) -> List[str]:
        vals = [n for n in (names or []) if isinstance(n, str) and n]
        if prompt_text is None:
            return vals
        keep = []
        for n in vals:
            if n in prompt_text:
                keep.append(n)
            else:
                logger.warning(
                    "skill rail: the router %s %r but the rendered fragment does "
                    "not contain it — dropping it rather than claiming the model "
                    "was shown it",
                    kind, n,
                )
        return keep

    kept_offered = _kept(offered, "offered")
    kept_delivered = _kept(delivered, "delivered")
    kept_loaded = [n for n in (loaded or []) if isinstance(n, str) and n]

    with _skill_rails_lock:
        rail = _skill_rails.get(key)
        if rail is None:
            rail = {
                "routing_id": None,
                "offered": [],
                "delivered": [],
                "loaded": [],
                "loaded_hashes": {},
                "delivered_versions": [],
            }
            _skill_rails[key] = rail
        if routing_id and not rail["routing_id"]:
            rail["routing_id"] = routing_id
        for field, incoming in (
            ("offered", kept_offered),
            ("delivered", kept_delivered),
            ("loaded", kept_loaded),
        ):
            bucket = rail[field]
            for name in incoming:
                if name not in bucket:
                    bucket.append(name)
        rail["delivered_versions"] = merge_delivered_versions(
            rail.get("delivered_versions"),
            copy_delivered_versions(delivered_versions, names=set(kept_delivered) | set(kept_loaded)),
        )
        # `setdefault`, because a rail created before this key existed is
        # still live in a long-running process mid-upgrade.
        digests = rail.setdefault("loaded_hashes", {})
        for name in kept_loaded:
            incoming_hash = (loaded_hashes or {}).get(name)
            if name in digests and digests[name] != incoming_hash:
                digests[name] = None      # two versions, one rail: claim neither
            else:
                digests[name] = incoming_hash
        # A run whose root span never reaches the exporter would sit here
        # forever. Same discipline as the pending-span buffer: bounded, oldest
        # evicted first.
        while len(_skill_rails) > _SKILL_RAIL_MAX:
            _skill_rails.popitem(last=False)
    return True


def mark_evaluation_run(trace_id: str) -> bool:
    """The run live NOW is an evaluation run (decimalai._evaluation), sent as ``trace_id``.

    Its trace goes out as ``source_type="evaluation"`` under that id, so the caller knows the
    id before the trace is assembled. Returns False when no run is live (nothing will be sent).
    """
    key = current_run_key()
    if key is None:
        return False
    with _skill_rails_lock:
        rail = _skill_rails.get(key)
        if rail is None:
            rail = {"routing_id": None, "offered": [], "delivered": [], "loaded": [],
                    "loaded_hashes": {}, "delivered_versions": []}
            _skill_rails[key] = rail
        # First mark wins: one OpenTelemetry run is one trace.
        rail.setdefault("evaluation_trace_id", trace_id)
        while len(_skill_rails) > _SKILL_RAIL_MAX:
            _skill_rails.popitem(last=False)
    return True


def _pop_skill_rail(tid: int) -> Optional[Dict[str, Any]]:
    """Take this run's rail, removing it. Pop, never peek — a rail read twice
    would hand one routing decision to two traces."""
    with _skill_rails_lock:
        return _skill_rails.pop(tid, None)


def _reset_skill_rails() -> None:
    """Drop every buffered rail. Test seam only."""
    with _skill_rails_lock:
        _skill_rails.clear()
    with _native_rails_lock:
        _native_rails.clear()


# ── Native loads ──────────────────────────────────────────────
# A framework's own skill loader (CrewAI's Agent(skills=...), Strands' AgentSkills, ...)
# loading a skill, as `decimalai._native` resolved it, held for the run whose trace is live
# when the load happens. Same join key and the same bounds as the skill rail above, but its
# own store: a run with native loads and no routing decision must not take the rail's
# routing branch, which assigns every skill list from the rail.
_native_rails: "OrderedDict[int, Any]" = OrderedDict()
_native_rails_lock = threading.Lock()


def native_loads_for_current_run() -> Optional[Any]:
    """The :class:`decimalai._native.NativeLoads` of the run whose trace is live now,
    created on first use; None when no run is live here (see :func:`current_run_key`)."""
    from ._native import NativeLoads

    key = current_run_key()
    if key is None:
        return None
    with _native_rails_lock:
        loads = _native_rails.get(key)
        if loads is None:
            loads = _native_rails[key] = NativeLoads()
            while len(_native_rails) > _SKILL_RAIL_MAX:
                _native_rails.popitem(last=False)
        return loads


def _pop_native_rail(tid: int) -> Optional[Any]:
    with _native_rails_lock:
        return _native_rails.pop(tid, None)


# ── Tools a program logs itself ───────────────────────────────
# `decimalai.log_tool_call()` inside an `agent_config()` run, held for that run's trace on the
# same key as the rails above. An open run's are never evicted (see `_open_runs`).
_logged_tools: "OrderedDict[int, List[Tuple[Optional[str], TraceSpan]]]" = OrderedDict()
_logged_tools_lock = threading.Lock()


def log_tool_step(step: TraceSpan) -> bool:
    """Keep a tool's step for the DecimalAI run open here, under the span open here. False when none is."""
    key = current_run_key()
    if key is None or not _is_run_trace(key):
        return False
    from opentelemetry import trace as trace_api

    inside = format(trace_api.get_current_span().get_span_context().span_id, "016x")
    with _spans_started_lock, _logged_tools_lock:
        _logged_tools.setdefault(key, []).append((inside, step))
        _evict_oldest(_logged_tools, _SKILL_RAIL_MAX)
    return True


#: Who records the tool spans of these instrumentation scopes, for what `log_tool_call()` says.
_RECORDS_ITS_TOOLS = {"pydantic-ai": "Pydantic AI", "openinference.instrumentation.crewai": "CrewAI"}


def whose_tool_runs_here() -> Optional[str]:
    """The framework whose tool runs here, when that tool is on a DecimalAI run already. None when none is."""
    key = current_run_key()
    if key is None or not spans_started(key):
        return None
    from opentelemetry import trace as trace_api

    span = trace_api.get_current_span()
    if not _runs_a_tool(getattr(span, "attributes", None) or {}):
        return None
    return _RECORDS_ITS_TOOLS.get(_scope_name(span), "this framework")


def _pop_logged_tools(tid: int) -> List[Tuple[Optional[str], TraceSpan]]:
    with _logged_tools_lock:
        return _logged_tools.pop(tid, [])


# ── Run links ─────────────────────────────────────────────────
# Who asked for a run, captured when the run STARTED and held until its trace is
# assembled — the same join, on the same key, for the same reasons as the skill
# rail above. The trace is assembled on the BatchSpanProcessor's worker thread
# (or whichever thread forces a flush), where the caller's context no longer
# exists: neither the `decimalai.start_trace()` the run was made inside, nor the
# observer that was configured when it began. The OTel trace_id is the one
# identifier both moments share.
#
# Two things ride a link, and they are the two the LangChain and ADK adapters
# capture at run start on their own rails:
#
#   * parent_trace_id — the enclosing generic trace, so the run's trace is filed
#     as its CHILD. Unlinked, one logical run ships as two unrelated root traces,
#     and the router's delivery stamp — written onto the enclosing trace as well
#     as onto this one (`skill_router._stamp_active_trace`) — is credited twice.
#   * on_trace — the caller's observer, handed a detached copy of the finished
#     trace once, before export. Captured at run start, so an `instrument()` call
#     made while the run is in flight cannot move it to a different observer.
#
# Recorded by an adapter (`decimalai.crewai` today) from a span processor's
# `on_start`, which runs on the caller's thread inside the caller's context —
# the only moment both answers are readable.


class RunLink(NamedTuple):
    """What a run's trace inherits from the context it was started in."""

    parent_trace_id: Optional[str] = None
    on_trace: Optional[Callable[[RunTrace], None]] = None


#: In-flight runs. Larger than the rail cap because every run of a linking
#: adapter records one, not only the runs that routed a skill. Same discipline:
#: a run whose root span never reaches the exporter must not pin its entry
#: forever, so the oldest is evicted first.
_RUN_LINK_MAX = 1024
_run_links: "OrderedDict[int, RunLink]" = OrderedDict()
_run_links_lock = threading.Lock()


def record_run_link(
    trace_id: int,
    *,
    parent_trace_id: Optional[str] = None,
    on_trace: Optional[Callable[[RunTrace], None]] = None,
) -> bool:
    """Record, once, what the run whose OTel trace is ``trace_id`` started with.

    FIRST write wins: a run's link is decided by the first span that records
    one — the run's start — and every later span of the same run is a no-op.
    Returns True when this call recorded the link.
    """
    if not trace_id:
        return False
    with _run_links_lock:
        if trace_id in _run_links:
            return False
        _run_links[trace_id] = RunLink(parent_trace_id or None, on_trace)
        while len(_run_links) > _RUN_LINK_MAX:
            _run_links.popitem(last=False)
    return True


def _pop_run_link(tid: int) -> Optional[RunLink]:
    """Take this run's link, removing it. Pop, never peek — like the rail, a
    link read twice would hand one run's observer a second trace."""
    with _run_links_lock:
        return _run_links.pop(tid, None)


def _reset_run_links() -> None:
    """Drop every buffered link. Test seam only."""
    with _run_links_lock:
        _run_links.clear()


#: `instrument(on_trace=...)`. The process's, not one exporter's: OpenTelemetry keeps the first
#: tracer provider it is given, so the exporter of a second `instrument()` call may see no run.
_on_trace: Optional[Callable[[RunTrace], None]] = None


def _notify_trace_observer(observer: Callable[[RunTrace], None], trace: RunTrace) -> None:
    """Hand ``observer`` a detached copy of ``trace``. Never raises.

    The same contract as the LangChain and ADK observers: a deep copy, so the
    observer cannot edit the trace that is about to be exported, and an observer
    that raises costs neither the run nor its trace — the failure is logged and
    export carries on.
    """
    try:
        observer(trace.model_copy(deep=True))
    except Exception:
        logger.exception("Trace observer failed for %s", trace.id)


#: Spans started per OTel trace on a DecimalAI pipeline, newest traces last. A run
#: that knows its own trace id reads it at exit (`spans_started`) to notice that
#: none of its model calls was traced. Bounded like the rail: oldest evicted first.
_SPANS_STARTED_MAX = 1024
_spans_started: "OrderedDict[int, int]" = OrderedDict()
_spans_started_lock = threading.Lock()


def _note_span_started(span: Any) -> None:
    try:
        tid = span.get_span_context().trace_id
    except Exception:
        return
    if not tid:
        return
    with _spans_started_lock:
        _spans_started[tid] = _spans_started.get(tid, 0) + 1
        _spans_started.move_to_end(tid)
        _evict_oldest(_spans_started, _SPANS_STARTED_MAX)


#: The traces of DecimalAI runs still open: the bounded tables here never evict them,
#: however many later traces start while one runs.
_open_runs: Set[int] = set()


def _evict_oldest(table: "OrderedDict[int, Any]", limit: int) -> None:
    """Trim ``table`` to ``limit``, oldest first, skipping the traces of open runs."""
    while len(table) > limit:
        victim = next((tid for tid in table if tid not in _open_runs), None)
        if victim is None:
            return
        del table[victim]


def spans_started(trace_id: int) -> Optional[int]:
    """How many spans a DecimalAI pipeline saw start in this trace, or None when it
    saw none (or the count was evicted by newer traces)."""
    with _spans_started_lock:
        return _spans_started.get(trace_id)


#: Traces rooted in a DecimalAI run span (tracer ``RUN_TRACER``: ``agent_config()``
#: runs, ``agent_run()``), noted when the root starts. A runs-only exporter sends
#: these alone; held back from every exporter outside them: the calls of a
#: provider traced for runs only (``providers._runs_only``). Bounded like the rail.
_RUN_TRACES_MAX = 4096
_run_traces: "OrderedDict[int, None]" = OrderedDict()
_run_traces_lock = threading.Lock()


def _run_root_trace_id(span: Any) -> Optional[int]:
    try:
        if getattr(span, "parent", None) is not None or _scope_name(span) != RUN_TRACER:
            return None
        return span.get_span_context().trace_id
    except Exception:
        return None


def _note_run_trace(span: Any) -> None:
    """At a DecimalAI run's root span start: its trace is a run's, and open."""
    tid = _run_root_trace_id(span)
    if tid is None:
        return
    with _spans_started_lock, _run_traces_lock:
        _open_runs.add(tid)
        _run_traces[tid] = None
        _run_traces.move_to_end(tid)
        _evict_oldest(_run_traces, _RUN_TRACES_MAX)


def _note_run_ended(span: Any) -> None:
    """At the run's root span end: its trace may be evicted again (after its export)."""
    tid = _run_root_trace_id(span)
    if tid is not None:
        with _spans_started_lock, _run_traces_lock:
            _open_runs.discard(tid)


def _is_run_trace(trace_id: Any) -> bool:
    with _run_traces_lock:
        return trace_id in _run_traces


def _held_back(span: Any, exporter: Any) -> bool:
    """Whether ``exporter`` keeps ``span`` from DecimalAI because it is outside a run.

    Inside a DecimalAI run every span is sent. Outside one, an exporter that exists
    for ``agent_config()`` runs alone (``runs_only``) sends nothing, and any exporter
    holds back the calls of a provider ``agent_config()`` traces for its runs only,
    wherever they sit (under the app's own request span, at the root).
    """
    if _is_run_trace(_get_trace_id(span)):
        return False
    if getattr(exporter, "runs_only", False):
        return True
    try:
        from .providers import _runs_only_scopes

        scopes = _runs_only_scopes()
    except Exception:
        return False
    scope = _scope_name(span)
    return bool(scopes) and any(scope.startswith(prefix) for prefix in scopes)


#: The run span's attribute naming the conversation it belongs to; the exporter
#: files it as the trace's ``session_id`` so a chat's turns group together.
SESSION_ID_ATTRIBUTE = "decimal.session_id"
#: Beside it when the framework had that id (Pydantic AI's ``conversation_id``) and not DecimalAI
#: (``RunTrace._framework_session_id``).
FRAMEWORK_SESSION_ATTRIBUTE = "decimal.framework_session"


class _AgentNameStamper:
    """A span processor that records, at span START, whose agent the span is, and the model it asks for.

    Start, not export: by export time the span is sitting on the
    ``BatchSpanProcessor`` worker thread, which has no idea which run produced
    it. At start we are still on the caller's thread, so the context can answer.

    Implements the OTel ``SpanProcessor`` protocol by duck typing, the same way
    :class:`DecimalSpanExporter` implements ``SpanExporter`` — so this module
    still imports with no OTel SDK present, and so the SDK can stay mocked in
    tests. That means implementing the protocol **in full**, private hooks
    included: the SDK calls ``_on_ending`` from inside ``span.end()``, and a
    stand-in missing it raises there, killing the span and every span above it.
    """

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        _note_span_started(span)
        _note_run_trace(span)
        try:
            existing = getattr(span, "attributes", None) or {}
            asked = existing.get("llm.model_name")
            if asked:
                span.set_attribute(_DECIMAL_ASKED_MODEL, asked)
            if getattr(span, "parent", None) is None:
                from ._provider_run import _enclosing_trace_id

                enclosing = _enclosing_trace_id()
                if enclosing:
                    span.set_attribute(_DECIMAL_ENCLOSING_TRACE, enclosing)
            name = _active_agent_name.get()
            if not name:
                return
            if existing.get(_DECIMAL_AGENT_NAME):
                return  # an explicit name on the span outranks the context
            span.set_attribute(_DECIMAL_AGENT_NAME, name)
        except Exception:  # pragma: no cover - stamping must never break a span
            logger.debug("Could not stamp the agent name onto a span", exc_info=True)

    def _on_ending(self, span: Any) -> None:
        return None

    def on_end(self, span: Any) -> None:
        _note_run_ended(span)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# ── the run scope ────────────────────────────────────────────────────────────

#: Name of the span :func:`agent_run` opens. Deliberately generic and stable:
#: it is the only span DecimalAI itself contributes to a trace, and the UI keys
#: waterfall grouping off names.
RUN_SPAN_NAME = "agent.run"

#: GenAI semconv marks an agent-invocation span with this operation name. The
#: exporter reads it two ways: ``_classify_span`` files the span as an AGENT
#: span, and ``_NON_LLM_OPERATIONS`` keeps it out of ``llm_calls`` even if some
#: framework decorates it with a model attribute.
_GENAI_OPERATION = "gen_ai.operation.name"
_GENAI_AGENT_NAME = "gen_ai.agent.name"
_INVOKE_AGENT = "invoke_agent"


@contextlib.contextmanager
def agent_run(
    agent_name: Optional[str] = None,
    *,
    span_name: str = RUN_SPAN_NAME,
    tracer_provider: Any = None,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """Wrap one logical agent run in a real parent span, named for its agent.

    This exists because a *provider* instrumentor (OpenInference's openai /
    anthropic / google-genai) has no idea what a run is. It sees one SDK call,
    emits one span, and — with nothing above it — that span is a ROOT: its own
    OTel ``trace_id``, its own DecimalAI trace. So the ordinary tool-use loop,
    which is at least two provider calls, arrives as N unrelated one-span traces
    with no key to group them by. Pydantic AI, which does no tracing of its own
    and rides entirely on the provider instrumentor, was observed fragmenting a
    single ``agent.run_sync()`` that way.

    Opening a span for the duration of the run fixes both halves at once:

    * **Structure.** The provider spans start inside this span's context, so
      OTel parents them under it — same ``trace_id``, real ``parent_span_id``.
      :class:`DecimalSpanExporter` buffers by trace and finalizes when a
      parentless root arrives, and now there is one. Note what this does NOT
      do: it adds the parent that genuinely wraps the calls and nothing else.
      A tool the model asked for is a step only once a later request carries
      its result (``_answered_calls``): asking alone would put a step in the
      waterfall that may never have run.
    * **Identity.** ``agent_name`` is published to :data:`_active_agent_name`
      for the duration, so :class:`_AgentNameStamper` stamps it on every span
      the run produces and the exporter files the trace under the right agent.
      A ContextVar, so eight concurrent runs of eight agents each get their own
      answer — which the exporter's process-wide ``default_agent_name``, fixed
      when the exporter was built, cannot give.

    Nesting is safe: an inner ``agent_run`` becomes a child span like any other,
    it does not start a second trace.

    Args:
        agent_name: Whose run this is. ``None`` leaves the surrounding context's
            answer (or the exporter's default) in place.
        span_name: Span name. Defaults to :data:`RUN_SPAN_NAME`.
        tracer_provider: The ``TracerProvider`` to open the span on. Defaults to
            the process-global one. Pass the provider the DecimalAI exporter is
            attached to when it is not the global — otherwise the parent span
            never reaches the exporter and the children stay orphaned.
        attributes: Extra span attributes.

    Yields:
        The OTel span, or ``None`` when the OTel SDK is unavailable (the name is
        still scoped, so any other rail reading the context still sees it).

    Example::

        import decimalai
        decimalai.init(anthropic=True)

        with decimalai.providers.agent_run("support-bot"):
            first = client.messages.create(...)      # one trace,
            second = client.messages.create(...)     # two nested LLM calls
    """
    token = _active_agent_name.set(agent_name) if agent_name else None
    try:
        try:
            from opentelemetry import trace as trace_api
        except ImportError:  # pragma: no cover - OTel ships as a core dep
            logger.debug("agent_run(): no OpenTelemetry SDK; scoping the name only")
            yield None
            return

        span_attrs: Dict[str, Any] = {_GENAI_OPERATION: _INVOKE_AGENT}
        if agent_name:
            # Both spellings on purpose: `gen_ai.agent.name` is the semconv key
            # other backends read, `decimal.agent_name` is the one THIS exporter
            # reads (and setting it here means the trace is named correctly even
            # on a pipeline that has no _AgentNameStamper installed).
            span_attrs[_GENAI_AGENT_NAME] = agent_name
            span_attrs[_DECIMAL_AGENT_NAME] = agent_name
        if attributes:
            span_attrs.update(attributes)

        provider = tracer_provider or trace_api.get_tracer_provider()
        tracer = provider.get_tracer(RUN_TRACER)
        # start_as_current_span records the exception and sets ERROR status by
        # default, which is what C10 ("a failing run produces exactly ONE trace,
        # marked errored") needs — the raising run still emits its one trace.
        with tracer.start_as_current_span(span_name, attributes=span_attrs) as span:
            yield span
    finally:
        if token is not None:
            _active_agent_name.reset(token)


def span_limits() -> Any:
    """The limits of a tracer provider DecimalAI makes: as many attributes on a span as it has.

    A model call's span holds its whole conversation, up to a dozen attributes a message, and
    OpenTelemetry keeps 128. Since 1.46 what doesn't fit is what comes last: in a loop of ten
    tool calls, the reply, its tokens and so its cost. A limit the environment sets stands.
    """
    from opentelemetry.sdk.trace import SpanLimits

    if os.environ.get("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT") or os.environ.get("OTEL_ATTRIBUTE_COUNT_LIMIT"):
        return SpanLimits()
    return SpanLimits(max_span_attributes=SpanLimits.UNSET)


def _say_what_a_limit_cost(spans: Sequence[Any]) -> None:
    """A run whose steps lost fields to OpenTelemetry's limit, said once per process with the fix.

    Only a provider the program made has one (:func:`span_limits`), and that provider is not
    DecimalAI's to change. OpenTelemetry's own line says "Attributes dict is full" and no more.
    """
    from .skill_router import _once_per_process

    cut = next((span for span in spans if getattr(span, "dropped_attributes", 0)), None)
    if cut is not None and _once_per_process("span_attribute_limit"):
        logger.warning(
            "decimalai: a step of this run has more than the %d fields OpenTelemetry keeps, so tokens, tools or "
            "the answer can be missing. Start your program with OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT=10000 (if it "
            "passes its own SpanLimits, set max_span_attributes=10000 there). Said once.",
            len(cut.attributes or ()))


def instrument(
    agent_name: Optional[str] = None,
    *,
    service_name: str = "decimal-agent",
    skills: Optional[List[Dict[str, Any]]] = None,
    skill_dirs: Optional[List[str]] = None,
    prompts: Optional[Dict[str, str]] = None,
    on_trace: Optional[Callable[[RunTrace], None]] = None,
) -> Any:
    """Install DecimalAI as an OpenTelemetry span exporter.

    Sets up a ``TracerProvider`` with a ``BatchSpanProcessor`` that
    sends completed spans to the DecimalAI backend.  Works with any
    framework that emits OTEL spans (CrewAI, AutoGen, Haystack, etc.).

    Args:
        agent_name: Default agent name. Defaults to the agent
            ``decimalai.init()`` named (or ``DECIMAL_AGENT_NAME``); with none,
            auto-detected from the root span's ``service.name`` resource
            attribute.
        service_name: OTEL service name for the resource.
            Defaults to ``"decimal-agent"``.
        prompts: Optional explicit static prompt templates
            (e.g. ``{"system": "..."}``). When set, these are recorded in the
            manifest instead of the rendered system prompt auto-harvested from
            spans — use this when the rendered prompt carries per-run content
            (RAG chunks, dates) that would otherwise flip the manifest hash.
        on_trace: Called with a copy of each run's finished trace, before it is
            sent: ``trace.id`` is what :func:`decimalai.eval` takes. It is called
            on the exporter's thread, :func:`decimalai.flush` waits for it, and an
            error in it is logged. A later call that gives none keeps it.

    Returns:
        The ``TracerProvider`` the exporter was installed on (also set as
        the global tracer provider). Callers that need to activate an
        instrumentor against this exact provider (e.g. the CrewAI / AG2
        activation in :func:`decimalai.init`) should pass it explicitly
        rather than rely on the global — OTEL honors
        ``set_tracer_provider`` only once per process.

    Raises:
        ImportError: If ``opentelemetry-sdk`` is not installed.

    Example::

        import decimalai
        decimalai.init()

        from decimalai.otel import instrument
        instrument()

        # Any OTEL-instrumented code now sends traces to DecimalAI
    """
    try:
        from opentelemetry import trace as trace_api
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        raise ImportError(
            "opentelemetry-sdk is required for instrument() but is missing "
            "(it ships as a core dependency of decimalai). "
            "Reinstall with: pip install decimalai"
        )

    from ._config import default_agent_name

    global _on_trace
    if on_trace is not None:
        _on_trace = on_trace
    agent_name = default_agent_name(agent_name)
    resource = Resource.create({SERVICE_NAME: service_name})
    # shutdown_on_exit=False + our own earlier hook: the SDK's default exit
    # flush runs too late to reach the background sender. See
    # _register_flush_atexit.
    provider = TracerProvider(resource=resource, shutdown_on_exit=False, span_limits=span_limits())

    # Resolve skills (auto-discover or explicit)
    resolved_skills = skills
    if not resolved_skills:
        try:
            from .skills import discover_skills
            resolved_skills = discover_skills(skill_dirs)  # an empty list: there are none
        except Exception:
            logger.debug("Skill auto-discovery failed", exc_info=True)

    exporter = DecimalSpanExporter(
        agent_name=agent_name, skills=resolved_skills, prompts=prompts
    )
    # Whose run is this? Recorded in the CONTEXT, not just on the exporter,
    # because only the first call in a process gets to own the pipeline: OTel
    # honours ``set_tracer_provider`` once, and an instrumentor binds its tracer
    # the first time it is enabled. So the provider built by a SECOND
    # instrument() call never sees a span, and before this the second agent's
    # traces were silently filed under the first agent's name. The stamper below
    # goes onto THIS provider; the one already installed on the first provider
    # reads the same ContextVar, so it picks the new name up too.
    if agent_name:
        _active_agent_name.set(agent_name)
    exporter._provider = provider
    provider.add_span_processor(_AgentNameStamper())
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace_api.set_tracer_provider(provider)
    _register_flush_atexit(provider)
    with _installed_providers_lock:
        _installed_providers.append(provider)
    # Asked for every trace: if a agent_config() already put an exporter for its runs
    # on the global provider (which this one cannot replace), it sends them all.
    from . import providers as _providers

    _providers._all_traces_wanted()

    logger.info(
        "DecimalAI OTEL exporter installed (agent_name=%s, service=%s)",
        agent_name,
        service_name,
    )
    return provider


class _ManifestRegistry:
    """Per-agent manifest state for an OTel exporter — always declares something.

    Two rules, both learned the hard way:

    **Always declare something.** The backend requires ``manifest_id`` on
    ingest (``require_manifest_on_ingest``, on by default and on in
    production), so an exporter that registers a manifest only when it
    happened to see a model/tool/prompt loses 100% of the traces that saw
    none — every Microsoft AutoGen run (its runtime spans carry no GenAI
    attributes at all) and every AG2/CrewAI turn that neither called a tool
    nor made a model call. Those traces 400'd. So a run with nothing to
    declare still registers: a snapshot with ZERO components, labelled
    ``undeclared``.

    Zero components is the honest encoding of "nothing to declare": every
    contract surface is ABSENT, which is what the diff engine reads as
    "not declared". The tempting alternative — synthesizing placeholder
    components (a model of ``provider="unknown"``, an empty tool registry) —
    writes a false claim into the contract AND makes the first real
    observation diff as ``provider: 'unknown' → 'openai'``, i.e. major /
    breaking. Absence says nothing; a placeholder says something wrong.

    **Never un-declare.** The accumulators are cumulative per agent, not per
    trace. A manifest describes the AGENT, not one turn: a turn where the
    model didn't call ``search`` has not REMOVED ``search``. Before this,
    ``seen_tools`` was rebuilt from each trace in isolation, so two identical
    turns of an unchanged AG2 agent (which declares tools only by *executing*
    them) registered two manifest versions and the platform reported
    ``tool_registry breaking/major "search removed"`` with a ``replay``
    decision — a fabricated breaking change on an agent nobody touched.
    Accumulating monotonically means the snapshot can grow (a genuine
    addition, which the diff calls minor/non-breaking) but never shrink.

    Another process starts from nothing, though, and its first runs may call
    other tools. So the tools the model was OFFERED are the agent's wherever a
    span says them (:func:`_tools_offered`), and the ones runs were seen to
    call count only for an agent none of whose spans does.

    Same reason a "nothing observed" trace that follows a populated one
    reuses the last manifest instead of registering the empty snapshot: an
    empty snapshot ON TOP of a populated one is exactly the "everything was
    removed" diff, the worst version-history poisoning available.

    And when nothing has ever been observed for an agent that the workspace
    ALREADY has an active manifest for (a redeploy, another rail, an explicit
    ``decimalai.register_manifest``), the existing manifest is adopted rather
    than a fresh ``undeclared`` version minted on top of it — "nothing to
    declare" means "running under the contract already declared".
    """

    def __init__(
        self,
        skills: Optional[List[Dict[str, Any]]] = None,
        prompts: Optional[Dict[str, str]] = None,
    ):
        self._skills = skills
        # Explicit static prompt templates ({"system": ...}); when set, these
        # win over the rendered system prompt auto-harvested from spans.
        self._explicit_prompts = prompts
        self._lock = threading.Lock()
        self._by_agent: Dict[str, "_AgentManifestState"] = {}

    def manifest_id_for(
        self,
        agent_name: str,
        *,
        model: Optional[Dict[str, Any]] = None,
        tools: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
        prompts: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """Fold one trace's observations in and return the manifest id to stamp.

        ``tools`` is ``{"offered": {name: tool}, "called": {name: tool}}``.

        Returns None when the SDK is disabled, or when registration failed: the
        platform has stored no id for this trace yet, so the caller must hold it
        (``reregister_refused``) rather than send it.
        """
        from . import _config

        if not _config._is_enabled():
            return None

        with self._lock:
            state = known_agent(self._by_agent, agent_name, _AgentManifestState)

            # Monotonic merge — first observation of each component wins, and
            # nothing is ever dropped. See the class docstring.
            for how, seen in (tools or {}).items():
                known = state.tools[how]
                add_tools(known, {name: tool for name, tool in seen.items()
                                  if name not in OWN_TOOLS and name not in known})
            if state.model is None and model:
                state.model = model
            for prompt_name, prompt_text in (prompts or {}).items():
                state.prompts.setdefault(prompt_name, prompt_text)

            declared_tools = list((state.tools["offered"] or state.tools["called"]).values()) or None
            declared_models = {"default": state.model} if state.model else None
            declared_prompts = self._explicit_prompts or (state.prompts or None)
            undeclared = not (
                declared_tools or declared_models or declared_prompts or self._skills
                or _config.declared(agent_name)
            )

            if undeclared:
                if state.manifest_id is not None:
                    # Already have an id (adopted, or an earlier undeclared
                    # registration). Re-registering the empty snapshot would be
                    # a no-op at best; keep the id.
                    return state.manifest_id
                if not state.adoption_checked:
                    state.adoption_checked = True
                    adopted = self._adopt_active_manifest(agent_name)
                    if adopted:
                        state.manifest_id = adopted
                        logger.info(
                            "Nothing to declare for agent %s — reusing its active "
                            "manifest %s rather than registering an empty version",
                            agent_name, adopted,
                        )
                        return adopted

            snapshot = _config.version_of(
                agent_name,
                shows=[*(["tools"] if state.tools["offered"] else []), *(["skills"] if self._skills is not None else [])],
                tools=declared_tools,
                models=declared_models,
                prompts=declared_prompts,
                skills=self._skills,
                # A named label instead of the backend's v1/v2/v3 auto-increment,
                # so the timeline reads "undeclared → v1" (first declaration)
                # rather than "v1 → v2" (which reads as a change to a contract
                # that was never declared). Labels with no `vN` token don't
                # participate in auto-increment, so this doesn't consume v1.
                version_label=_UNDECLARED_LABEL if undeclared else None,
            )

            if not state.tracker.check_and_update(snapshot):
                # Already registered. Not always the latest one: what a person declared
                # (`register_manifest()`) can go back to what it was.
                state.manifest_id = state.tracker.id_of(snapshot) or state.manifest_id
                return state.manifest_id

            try:
                client = _config._get_client()
                result = client.register_manifest(snapshot)
                state.manifest_id = result.get("manifest_id", snapshot.id)
                state.tracker.registered_as(snapshot, state.manifest_id)
                state.refused = None
                logger.info(
                    "Registered manifest %s from OTel spans (agent=%s, hash=%s, "
                    "components=%d)",
                    state.manifest_id,
                    agent_name,
                    snapshot.manifest_hash[:12],
                    len(snapshot.components),
                )
            except Exception as exc:
                logger.warning(
                    "decimalai: could not register %s's manifest from OTel spans "
                    "(%s: %s); its trace is held and retried in the background.",
                    agent_name, type(exc).__name__, str(exc)[:200],
                )
                logger.debug("OTel manifest registration for %s failed", agent_name,
                             exc_info=True)
                _config._sender.record_manifest_error(exc)
                # Forget the hash so the NEXT trace retries too, and return no id:
                # the caller holds this trace on the background sender, which
                # re-registers (`reregister_refused`) and stamps the id the
                # platform stored. Every id we have is wrong for this trace. The
                # snapshot's own is a client-side uuid the platform never stored,
                # an earlier version's lacks what this run declared, and no id at
                # all is rejected too: until 2026-11-18 stamping the snapshot's id
                # cost exactly one trace per failed registration (a ReadTimeout on
                # 2026-11-17, answered 400 "manifest_id ... does not exist").
                state.tracker.reset()
                state.refused = _config._RefusedVersion(snapshot, exc, self._remember)
                return None
            return state.manifest_id

    def reregister_refused(self, agent_name: str) -> Optional[str]:
        """Ask for ``agent_name``'s refused version again: the id it is stored under, or None while it isn't.

        Runs on the background sender (`_config.submit_trace_pending_manifest`),
        once per step of its ladder. The network call is made OUTSIDE the lock:
        the exporter thread takes it for every trace it finalizes. Raises when
        waiting can't change the platform's answer.
        """
        from . import _config

        with self._lock:
            state = self._by_agent.get(agent_name)
            if state is None:  # see `known_agent`: hundreds of other agents ran while this trace was held
                raise RuntimeError(f"decimalai: the version of agent '{agent_name}' that a trace waited for is forgotten")
            if state.refused is None:
                # Registered since (by a later trace, or an earlier held one).
                return state.manifest_id
            version = state.refused
        if _config._is_final(version.refusal):
            raise version.given_up()
        return version.ask_again()

    def _remember(self, snapshot: Any, manifest_id: str) -> None:
        """The platform took a version it had refused."""
        with self._lock:
            state = self._by_agent.get(snapshot.agent_name)
            # Only if nothing newer replaced it while the request was out: a later
            # trace that grew the manifest owns the agent's id from then on.
            if state and state.refused and state.refused.snapshot.manifest_hash == snapshot.manifest_hash:
                state.refused = None
                state.manifest_id = manifest_id
                state.tracker.registered_as(snapshot, manifest_id)
        logger.info(
            "Registered manifest %s from OTel spans on retry (agent=%s, hash=%s)",
            manifest_id, snapshot.agent_name, snapshot.manifest_hash[:12],
        )

    def _adopt_active_manifest(self, agent_name: str) -> Optional[str]:
        """The id of ``agent_name``'s already-active manifest, if it has one."""
        from . import _config

        try:
            client = _config._get_client()
            resp = client.list_manifests(limit=20, agent_name=agent_name)
            for manifest in (resp or {}).get("manifests") or []:
                if (
                    manifest.get("status") == "active"
                    and manifest.get("agent_name") == agent_name
                    and manifest.get("id")
                ):
                    return str(manifest["id"])
        except Exception:
            # Best-effort: a lookup failure (or an unexpected response shape)
            # just means we register the undeclared snapshot instead.
            logger.debug(
                "Could not look up an existing manifest for %s", agent_name,
                exc_info=True,
            )
        return None


class _AgentManifestState:
    """One agent's cumulative manifest view inside a :class:`_ManifestRegistry`."""

    __slots__ = (
        "tracker", "manifest_id", "refused", "tools", "model", "prompts", "adoption_checked",
    )

    def __init__(self) -> None:
        self.tracker = ManifestTracker()
        self.manifest_id: Optional[str] = None
        #: The version the platform refused and has not stored since
        #: (`_config._RefusedVersion`); the traces it was for are held until it does.
        self.refused: Any = None
        self.tools: Dict[str, Dict[str, Dict[str, Any]]] = {"offered": {}, "called": {}}
        self.model: Optional[Dict[str, Any]] = None
        self.prompts: Dict[str, str] = {}
        self.adoption_checked = False


#: The tracer DecimalAI's own run spans come from (`agent_config()` runs, `agent_run()`).
RUN_TRACER = "decimalai"


class DecimalSpanExporter:
    """OpenTelemetry ``SpanExporter`` that routes spans to DecimalAI.

    Implements the OTEL ``SpanExporter`` protocol via duck typing.
    Spans are grouped by ``trace_id``, converted to ``RunTrace`` objects,
    and sent via the ``BackgroundSender``.

    Args:
        agent_name: Default agent name for all traces. If ``None``,
            auto-detected from the root span's service name or
            the first span with an agent-like name.
    """

    def __init__(
        self,
        agent_name: Optional[str] = None,
        skills: Optional[List[Dict[str, Any]]] = None,
        prompts: Optional[Dict[str, str]] = None,
    ):
        self.default_agent_name = agent_name
        self._skills = skills
        # Explicit static prompt templates ({"system": ...}); when set, these
        # win over the rendered system prompt auto-harvested from spans. The
        # registry below applies that precedence — kept here as the record of
        # what this exporter was constructed with.
        self._explicit_prompts = prompts
        # Manifest tracking state — per agent name, cumulative. One process can
        # export traces for several agents (the name is auto-detected from each
        # root span), and the manifest hash does NOT include the agent name, so
        # a single shared tracker would hand agent B the id it minted for A.
        self._manifests = _ManifestRegistry(skills=skills, prompts=prompts)
        # Spans of one trace can arrive across multiple export() batches, so
        # buffer them by trace_id and finalize once the root span shows up.
        self._pending: Dict[int, List[Any]] = defaultdict(list)
        self._pending_lock = threading.Lock()
        # The tracer provider this exporter was attached to, when DecimalAI attached
        # it (`otel.instrument()`, `decimalai.providers`). See _without_sdk_duplicates.
        self._provider: Any = None
        # Set by `decimalai.providers` on an exporter it attached only for
        # agent_config() runs, and cleared once anything asks for more: the
        # exporter then sends only traces rooted in a DecimalAI run.
        self.runs_only = False
        # Traces whose root was held back (`_held_back`): their other spans are
        # dropped too, rather than buffered for a root that will not come.
        self._held_traces: "OrderedDict[int, None]" = OrderedDict()

    def export(self, spans: Sequence[Any]) -> Any:
        """Export a batch of OTEL spans, grouped into DecimalAI traces.

        Args:
            spans: Sequence of ``ReadableSpan`` objects from the OTEL SDK.

        Returns:
            ``SpanExportResult.SUCCESS`` on success.
        """
        try:
            from opentelemetry.sdk.trace.export import SpanExportResult
        except ImportError:
            # If somehow called without OTEL installed, just succeed silently
            return None

        # Every threaded Anthropic turn, as it arrives: a later turn of the thread is
        # restored from it (_thread_input), in this trace or another. Before the filter
        # below: what a turn inside a run was given includes the thread's turns before it.
        _note_thread_turns(spans)

        # Outside a DecimalAI run, what agent_config()'s runs-only tracing must not
        # send is dropped here, before it is buffered: nothing waits for a root that
        # is not DecimalAI's to send.
        held = [span for span in spans if _held_back(span, self)]
        if held:
            held_ids = {id(span) for span in held}
            spans = [span for span in spans if id(span) not in held_ids]
            # A held-back root ends last: what was buffered under it (an HTTP
            # client's spans) goes with it, and so does anything later in its trace.
            gone = {_get_trace_id(span) for span in held if _get_parent_span_id(span) is None}
            if gone:
                with self._pending_lock:
                    for tid in gone:
                        self._pending.pop(tid, None)
                        self._held_traces[tid] = None
                        self._held_traces.move_to_end(tid)
                    while len(self._held_traces) > _RUN_TRACES_MAX:
                        self._held_traces.popitem(last=False)
        if self._held_traces:
            with self._pending_lock:
                spans = [span for span in spans if _get_trace_id(span) not in self._held_traces]
        if not spans:
            return SpanExportResult.SUCCESS

        # A trace's spans can arrive across several export() calls — the
        # BatchSpanProcessor flushes on a timer (5s by default), so any agent
        # run longer than that delay is delivered in pieces. Buffer spans by
        # trace_id and only finalize a trace once its root span (parent is
        # None) arrives. The root always ends last, so by the time it shows up
        # every child has been buffered. Without this, a single agent run
        # fragments into one DecimalAI trace per batch.
        ready: List[int] = []
        with self._pending_lock:
            for span in spans:
                tid = _get_trace_id(span)
                self._pending[tid].append(span)
                if _get_parent_span_id(span) is None:
                    ready.append(tid)
            groups = [
                (tid, self._pending.pop(tid))
                for tid in ready
                if tid in self._pending
            ]
            # A trace whose ROOT span never reaches this
            # exporter (root owned by another tracer, sampled out, or the process
            # killed mid-run) would buffer its children in _pending forever — an
            # unbounded memory leak in a long-lived agent host. Cap the buffer and
            # drop the oldest traces (FIFO; defaultdict preserves insertion order).
            _MAX_PENDING_TRACES = 1000
            while len(self._pending) > _MAX_PENDING_TRACES:
                self._pending.pop(next(iter(self._pending)), None)

        for tid, group in groups:
            self._finalize_trace(tid, group)

        return SpanExportResult.SUCCESS

    def _finalize_trace(self, tid: int, group: List[Any]) -> None:
        """Assemble one trace_id's buffered spans into a RunTrace and send it."""
        # Taken before anything can fail, so a run whose trace is never sent does not
        # leave its native loads in the shared store until the cap evicts them.
        native = _pop_native_rail(tid)
        logged = _pop_logged_tools(tid)
        root = next((span for span in group if _get_parent_span_id(span) is None), None)
        try:
            result = self._assemble_trace(group, logged)
            if result is not None:
                _say_what_a_limit_cost(group)
                run_trace, seen_model, seen_tools, seen_prompts = result
                root_attrs = getattr(root, "attributes", None) or {}
                if not run_trace.session_id:
                    run_trace.session_id = session_id_of(root_attrs.get(SESSION_ID_ATTRIBUTE))
                    run_trace._framework_session_id = bool(root_attrs.get(FRAMEWORK_SESSION_ATTRIBUTE))
                if any((getattr(span, "attributes", None) or {}).get("decimal.prompt.source")
                       for span in group):
                    # A agent_config() run: its prompt is saved in DecimalAI already, and the
                    # text the model saw has placeholder values filled in (names only
                    # leave the process, D8) and its skill list appended.
                    seen_prompts = {}
                agent_name = run_trace.agent_name or "otel-agent"
                # Stamp the manifest onto the trace AFTER registration — the
                # trace was assembled before it ran, and without an id the
                # backend rejects the trace under require_manifest_on_ingest.
                # A run that observed no model/tool/prompt still gets one (see
                # _ManifestRegistry). None means the registration failed: _send
                # holds the trace until a retry lands.
                run_trace.manifest_id = self._maybe_register_manifest(
                    agent_name, seen_model, seen_tools, seen_prompts
                )
                # The skills rail, if this run had one. Deliberately AFTER the
                # manifest stamp and outside _assemble_trace: four already
                # declared fields assigned on a finished object, so nothing
                # about trace shape, identity or manifest registration can move.
                rail = _pop_skill_rail(tid)
                if rail:
                    # A body the agent pulled with load_skill WAS delivered —
                    # it reached the model — so `loaded` folds into `delivered`.
                    #
                    # It deliberately does NOT fold into `offered`. That field is
                    # `skills_offered_in_prompt`: a claim that the name appeared
                    # in the prompt the model was shown, which is why
                    # record_skill_rail filters offered/delivered against the
                    # rendered fragment and drops anything absent. `loaded`
                    # arrives from a tool call and never passes that filter, so
                    # unioning it in here re-imported through the back door
                    # exactly the unverified claim the filter exists to reject.
                    # The ladder loaded ⊆ delivered still holds; loaded ⊆ offered
                    # does not, and should not — a skill loaded by name we cannot
                    # find in the fragment is a real signal, not a rounding error.
                    loaded = set(rail["loaded"])
                    delivered = set(rail["delivered"]) | loaded
                    offered = set(rail["offered"]) | set(rail["delivered"])
                    run_trace.routing_id = rail["routing_id"]
                    run_trace.skills_offered_in_prompt = sorted(offered)
                    run_trace.skills_delivered = sorted(delivered)
                    run_trace.skills_loaded_by_agent = sorted(loaded)
                    run_trace.skills_delivered_versions = copy_delivered_versions(
                        rail.get("delivered_versions"), names=delivered,
                    )
                    # The VERSION of each loaded body, where the rail carries
                    # one. This cannot change which skills the trace reports as
                    # activated: every name added here is already in
                    # `skills_loaded_by_agent`, which the backend unions into
                    # the activation set and dedupes by name with the
                    # `active_skills` entry winning
                    # (trace_service._record_skill_activations). The single
                    # observable difference is `TraceSkillActivation.skill_hash`,
                    # null until now — which is what broke the join from a
                    # measured lift back to the version that produced it.
                    # A name with no hash is not added: it would carry nothing
                    # the plain string in `skills_loaded_by_agent` does not.
                    # An evaluation run (`mark_evaluation_run`): marked, under the id its
                    # caller was handed.
                    if rail.get("evaluation_trace_id"):
                        run_trace.id = UUID(rail["evaluation_trace_id"])
                        run_trace.source_type = SourceType.EVALUATION
                    digests = rail.get("loaded_hashes") or {}
                    if digests:
                        already = {
                            e.get("name") for e in (run_trace.active_skills or [])
                            if isinstance(e, dict)
                        }
                        for sname in sorted(loaded):
                            shash = digests.get(sname)
                            if shash and sname not in already:
                                run_trace.active_skills.append(
                                    {"name": sname, "hash": shash}
                                )
                # Disk skills the SDK did not inject. After the rail merge, so
                # the rail's own names are excluded rather than re-inferred,
                # and so the assignments above cannot clobber the result.
                self._infer_skill_rungs(run_trace)
                # Skills the framework's own loader loaded in this run, with the version
                # the model received. After the inference, so a native activation replaces
                # an inferred entry of the same name rather than the other way round.
                if native:
                    native.apply(run_trace)
                # Who asked for this run, captured when it started (see
                # "Run links"). LAST, on the finished trace: the parent is part
                # of what the observer is handed, and the observer must see
                # exactly the trace that is exported.
                link = _pop_run_link(tid)
                if not run_trace.parent_trace_id:
                    run_trace.parent_trace_id = (link and link.parent_trace_id) or next(
                        (inside for span in group if (inside := (span.attributes or {}).get(_DECIMAL_ENCLOSING_TRACE))),
                        None)
                if link is not None:
                    if link.on_trace is not None:
                        _notify_trace_observer(link.on_trace, run_trace)
                if _on_trace is not None:
                    _notify_trace_observer(_on_trace, run_trace)
                self._send(run_trace)
        except Exception:
            logger.exception(
                "Failed to assemble trace from %d spans (trace_id=%s)",
                len(group),
                hex(tid),
            )
        finally:
            # This run's rail must not outlive this run, on the FAILURE path
            # too. The pop above only runs when assembly succeeded AND the run
            # had a rail, so a run whose assembly raised used to leave its entry
            # in the process-global _skill_rails store forever. That store is
            # capped at _SKILL_RAIL_MAX with oldest-first eviction, so the leak
            # is bounded in memory but NOT harmless: every stranded entry
            # occupies a slot and pushes a live run's rail out early, which
            # loses that run's routing_id. Popping again here is free — the pop
            # above already removed it, so this is a no-op on the happy path.
            _pop_skill_rail(tid)
            # The run link, for the same reason: a run whose assembly raised
            # must not hold a slot, or hand its observer to a later trace.
            _pop_run_link(tid)

    def _flush_pending(self) -> None:
        """Finalize every buffered trace, whether or not its root arrived.

        The last-chance path for force_flush/shutdown: emits traces whose root
        span never showed up (malformed trace, or the process exiting mid-run).
        Finalized traces are popped from the buffer, so this is idempotent.
        """
        with self._pending_lock:
            groups = list(self._pending.items())
            self._pending.clear()
        for tid, group in groups:
            self._finalize_trace(tid, group)

    def shutdown(self) -> None:
        """Flush any spans still buffered, then clean up."""
        self._flush_pending()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Flush buffered traces out to the backend."""
        self._flush_pending()
        return True

    def _infer_skill_rungs(self, run_trace: RunTrace) -> None:
        """Infer OFFERED / DELIVERED for disk skills the SDK did not inject.

        ``self._skills`` is disk-derived (``instrument(skills=...)`` else
        ``discover_skills()``), so it describes skills a harness may have put
        in the prompt itself. Prompt text establishes that the skill was put in
        front of the model, never that the model reached for it — so
        ``active_skills`` is untouched here. On this rail activation arrives
        only through a ``decimal.active_skills`` span attribute (an explicit
        declaration by the emitting framework) or a ``record_skill_rail``
        ``loaded`` entry.

        Called AFTER the rail merge in ``_finalize_trace``, for two reasons:
        the precedence rule needs this run's router-accounted names, and the
        merge assigns ``skills_delivered`` outright, so an earlier write would
        be discarded.
        """
        if not self._skills or not run_trace.llm_calls:
            return
        try:
            from .skills import infer_prompt_rungs

            # Passed split for readability; infer_prompt_rungs pools them —
            # see the trade-off note there on why suppression is blanket.
            router_offered = set(run_trace.skills_offered_in_prompt)
            router_delivered = set(run_trace.skills_delivered) | set(run_trace.skills_loaded_by_agent)
            offered, delivered = infer_prompt_rungs(
                (call.rendered_input for call in run_trace.llm_calls),
                self._skills,
                router_offered=router_offered,
                router_delivered=router_delivered,
            )
            if not offered and not delivered:
                return
            # NO delivered->offered fold here: see the note on the same site
            # in langchain.py. Tier-2 matches a BODY whose name may never
            # appear in the prompt, so folding would assert a menu row that was
            # never shown.
            run_trace.skills_offered_in_prompt = sorted(
                set(run_trace.skills_offered_in_prompt) | set(offered)
            )
            run_trace.skills_delivered = sorted(
                set(run_trace.skills_delivered) | set(delivered)
            )
        except Exception:
            logger.debug("Skill prompt-presence inference failed", exc_info=True)

    # ── Trace assembly ─────────────────────────────────────

    def _without_sdk_duplicates(self, otel_spans: List[Any]) -> List[Any]:
        """The Anthropic SDK's own call spans, dropped where OpenInference records the same calls.

        anthropic >= 1.14 traces each API call itself, by default without the
        messages. With OpenInference's Anthropic instrumentor on, every call is
        then recorded twice. For a plain request the SDK's span sits inside
        OpenInference's, and `content_from_wrapper` below merges the two (the SDK's
        model and max_tokens, OpenInference's content). For `messages.stream()` the
        two are siblings, because the request goes out after OpenInference's span
        stops being current, and with no run around the stream each is a trace of
        its own. So the SDK's call spans that are not inside OpenInference's are
        dropped, with whatever was recorded under them (an HTTP client's spans),
        when this trace holds OpenInference's record of Anthropic calls, or when
        DecimalAI bound the instrumentor to this exporter's provider. Anywhere else
        the SDK's span is kept, as it may be the only record.
        """
        calls = [span for span in otel_spans if _is_anthropic_sdk_call(span)]
        if not calls:
            return otel_spans
        recorded_here = {_get_span_id(span) for span in otel_spans
                         if _scope_name(span).startswith(_OPENINFERENCE_ANTHROPIC_SCOPE)}
        if not recorded_here:
            try:
                from .providers import _openinference_bound_to

                if not _openinference_bound_to("anthropic", self._provider):
                    return otel_spans
            except Exception:
                return otel_spans
        dropped = {_get_span_id(span) for span in calls
                   if _get_parent_span_id(span) not in recorded_here}
        dropped.discard(None)
        if not dropped:
            return otel_spans
        grew = True
        while grew:  # and what was recorded under a dropped span
            grew = False
            for span in otel_spans:
                span_id = _get_span_id(span)
                if span_id not in dropped and _get_parent_span_id(span) in dropped:
                    dropped.add(span_id)
                    grew = True
        return [span for span in otel_spans if _get_span_id(span) not in dropped]

    def _assemble_trace(
        self, otel_spans: List[Any], logged: Sequence[Tuple[Optional[str], TraceSpan]] = (),
    ) -> Optional[tuple]:
        """Convert a group of OTEL spans (same trace_id) to a RunTrace.

        ``logged`` are the tools the program logged itself, each with the id of the span it was under.

        Returns:
            Tuple of (RunTrace, seen_model, seen_tools, seen_prompts) or None.
        """
        from . import _config

        if not _config._is_enabled():
            return None
        otel_spans = self._without_sdk_duplicates(otel_spans)

        trace_spans: List[TraceSpan] = []
        llm_calls: List[LlmCallRecord] = []
        agent_name = self.default_agent_name
        root_started: Optional[datetime] = None
        root_ended: Optional[datetime] = None
        # What the run was asked and answered: by its top step, else by its agent's own
        # step, else by the calls to the model.
        asked: Dict[str, Optional[str]] = {}
        answered: Dict[str, Optional[str]] = {}
        calls: List[_ModelCall] = []
        trace_status = Status.SUCCESS
        error_message: Optional[str] = None
        # Manifest auto-detection accumulator
        seen_tools: Dict[str, Dict[str, Dict[str, Any]]] = {"offered": {}, "called": {}}
        # Skill tracking — merge from OTEL span attributes + auto-detection
        active_skills: Dict[str, Optional[str]] = {}

        # ── Preserve the shape the framework actually emitted ──
        # A TraceSpan is identified by a UUID we mint, while OTel identifies a
        # span by a 64-bit id and names its parent by that id. So the parent
        # link can only be carried across if every span's UUID is known BEFORE
        # any span is built — a child is frequently exported ahead of its
        # parent (children end first, and BatchSpanProcessor preserves that
        # order), so resolving lazily during the loop would drop exactly the
        # links that matter. Mint the whole id map up front, then translate.
        #
        # This used to be `parent_span_id=None` on every span, which flattened
        # every trace on the OTel rail — CrewAI, AG2, Microsoft AutoGen,
        # raw-provider instrumentors and hand-rolled OTel alike — into a list
        # of same-level siblings. The waterfall then showed an 8-span agent run
        # as eight unrelated roots: no nesting, no "this LLM call happened
        # inside that tool", and no way to tell a retry from a sub-agent.
        span_uuids: Dict[str, Any] = {}
        for otel_span in otel_spans:
            sid = _get_span_id(otel_span)
            if sid is not None and sid not in span_uuids:
                span_uuids[sid] = uuid4()

        # ── One model call, two instrumentors ──
        # Instrumentors stack. CrewAI <= 1.15 routes through LiteLLM, which
        # calls the `openai` SDK, and the documented install enables an
        # instrumentor for BOTH — so a single completion emits an
        # `openai ChatCompletion` span nested inside a `litellm completion`
        # span, each carrying the same model and the same token counts. Recorded
        # naively that is one call reported twice: doubled token counts, doubled
        # cost, and nothing in the contract catches it because every field on
        # both records is individually valid.
        #
        # A real model call is a LEAF. An LLM span with an LLM span inside it is
        # a wrapper around that call, so the wrapper is dropped and the
        # innermost span — the one closest to the wire — is kept. This also
        # stays correct if a wrapper genuinely issues several calls: it has
        # several LLM children, and those children are the calls.
        #
        # The innermost span is not always the one with the content. anthropic
        # >= 1.15 traces its own API calls, and by default its span carries the
        # model and the tokens but not the messages (its `content_mode` is
        # `metadata_only`); under `init(anthropic=True)` that span sits inside
        # OpenInference's, which has the prompt and the completion. Keeping the
        # inner span alone shipped the call with no rendered_input, no output
        # and no previews. So a call whose span carries no content takes it from
        # its wrapper, when the wrapper wraps that one call and nothing else.
        llm_span_ids: set = set()
        llm_parent_ids: set = set()
        llm_children: Dict[str, List[str]] = {}
        llm_attrs: Dict[str, Dict[str, Any]] = {}
        for otel_span in otel_spans:
            _a = dict(getattr(otel_span, "attributes", None) or {})
            if not _model_called(otel_span, _a):
                continue
            _sid = _get_span_id(otel_span)
            if _sid is not None:
                llm_span_ids.add(_sid)
                llm_attrs[_sid] = _a
            _pid = _get_parent_span_id(otel_span)
            if _pid is not None:
                llm_parent_ids.add(_pid)
                if _sid is not None:
                    llm_children.setdefault(_pid, []).append(_sid)
        wrapper_llm_span_ids = llm_span_ids & llm_parent_ids
        content_from_wrapper: Dict[str, Dict[str, Any]] = {}
        for _wid in wrapper_llm_span_ids:
            _kids = llm_children.get(_wid) or []
            if len(_kids) != 1:
                continue
            _wrapper, _call = llm_attrs.get(_wid) or {}, llm_attrs.get(_kids[0]) or {}
            if _carries_content(_wrapper) and not _carries_content(_call):
                content_from_wrapper[_kids[0]] = _wrapper

        # A wrapper around one call and nothing else is that call told twice, so it is no step of
        # the run either: what is under it goes under what it was under. Unless it failed and the
        # call didn't, which only its own step can say.
        children: Dict[str, List[Any]] = {}
        for otel_span in otel_spans:
            children.setdefault(_get_parent_span_id(otel_span) or "", []).append(otel_span)
        told_twice = {
            _get_span_id(otel_span): _get_parent_span_id(otel_span) for otel_span in otel_spans
            if _get_span_id(otel_span) in wrapper_llm_span_ids and len(children[_get_span_id(otel_span) or ""]) == 1
            and _status_of(otel_span) == _status_of(children[_get_span_id(otel_span) or ""][0])
        }
        for sid, over in told_twice.items():
            for _ in told_twice:
                if over not in told_twice:
                    break
                over = told_twice[over]
            span_uuids[sid] = span_uuids.get(over) if over else None

        # ── Whose run was this? ──
        # The exporter's own ``default_agent_name`` is fixed when the exporter
        # is BUILT, and on this rail that is once per process: OTel honours
        # ``set_tracer_provider`` once, and every instrumentor binds its tracer
        # the first time it is enabled. So a second ``instrument(agent_name=B)``
        # in the same process changes nothing — B's spans still reach A's
        # exporter and every one of B's traces is filed under A. The name has to
        # travel WITH the span, which is what ``decimal.agent_name`` is for
        # (set by the caller directly, or stamped at span start by
        # :class:`_AgentNameStamper` from the agent active in that context).
        # The root span's answer wins; any span's beats the process-wide guess.
        root_declared: Optional[str] = None
        any_declared: Optional[str] = None
        for otel_span in otel_spans:
            declared = _get_attributes(otel_span).get(_DECIMAL_AGENT_NAME)
            if not isinstance(declared, str) or not declared:
                continue
            if any_declared is None:
                any_declared = declared
            if root_declared is None and _get_parent_span_id(otel_span) is None:
                root_declared = declared
        if root_declared or any_declared:
            agent_name = root_declared or any_declared

        # ── A tool's outcome, on the call that asked for it ──
        # The model's request (a ``tool_call`` part of the LLM span's output) carries the
        # arguments in full but no outcome; the ``execute_tool`` span carries the outcome,
        # and a preview of its input capped at 200 characters, which a long absolute path
        # fills before the script's name. GenAI semconv gives both the same call id, so
        # join them after the loop, the way the ADK adapter joins a tool's answer onto
        # the model's request. Unjoined, a tool call stays RUNNING: requested, unseen.
        requested_calls: Dict[str, ToolCallRecord] = {}
        tool_outcomes: List[tuple] = []
        ended_the_run: List[tuple] = []  # tools that failed and, as far as is known yet, gave nothing back
        tool_turns: List[_ToolTurn] = []
        frameworks_tools: Set[Any] = set()  # the steps of tools a framework ran and recorded
        by_id = {_get_span_id(span): span for span in otel_spans}
        others = _steps_of_others(by_id, llm_span_ids)
        sent_again = _sent_again(by_id, llm_span_ids, others)

        for otel_span in otel_spans:
            attrs = _get_attributes(otel_span)
            name = _get_span_name(otel_span)
            inside_a_tool = _inside_a_tool(otel_span, by_id)
            its_own = _get_span_id(otel_span) not in others
            if not inside_a_tool:
                for tool in _tools_offered(attrs):
                    seen_tools["offered"].setdefault(tool["name"], tool)
            parent_id = _get_parent_span_id(otel_span)
            span_id_str = _get_span_id(otel_span)
            started_at = _ns_to_datetime(getattr(otel_span, "start_time", None))
            ended_at = _ns_to_datetime(getattr(otel_span, "end_time", None))
            # This span's identity, and its parent's — but only when the parent
            # is one of the spans in this trace. A parent that never reached
            # this exporter (owned by another tracer, sampled out, or dropped
            # from an over-full buffer) stays unset rather than becoming a
            # dangling pointer the UI cannot resolve.
            span_uuid = span_uuids.get(span_id_str) if span_id_str else None
            if span_uuid is None:
                span_uuid = uuid4()
            parent_uuid = span_uuids.get(parent_id) if parent_id else None

            # Track root span timing
            if parent_id is None:
                root_started = started_at
                root_ended = ended_at
                # Auto-detect agent name from root span
                if not agent_name:
                    agent_name = _extract_service_name(otel_span) or name
                # Prefer the root span's own input/output for the trace-level
                # previews — the root span is the agent's overall turn.
                # CrewAI's kickoff_async() records "{}" for a job given no inputs: no question.
                asked["top"] = _question(attrs) if attrs.get("input.value") != "{}" else None
                answered["top"] = _answer(attrs)

            # Did the run fail? What ends a run reaches its top step. A failure further down
            # is the run's when its agent's own step failed, not when a tool did or somebody
            # the agent asked: it was told, and went on. Nor when Claude had lost the conversation
            # and was sent it again.
            span_status = _status_of(otel_span)
            failure = _why_it_failed(otel_span) if span_status == Status.ERROR else None
            is_top = parent_id not in by_id
            if (span_status == Status.ERROR and span_id_str not in sent_again
                    and (is_top or (its_own and not _runs_a_tool(attrs)))):
                trace_status = Status.ERROR
                if is_top or error_message is None:
                    error_message = failure or error_message

            # Preserve active_skills from external OTEL span attributes
            span_skills = attrs.get("decimal.active_skills") or attrs.get("active_skills")
            if span_skills and isinstance(span_skills, (list, tuple)):
                for entry in span_skills:
                    if isinstance(entry, str) and entry not in active_skills:
                        active_skills[entry] = None
                    elif isinstance(entry, dict):
                        sname = entry.get("name", "")
                        if sname and sname not in active_skills:
                            active_skills[sname] = entry.get("hash")

            model = _model_called(otel_span, attrs)
            if model and _get_span_id(otel_span) in wrapper_llm_span_ids:
                # A wrapper around another LLM span, not a second call to the
                # model. Skipped so the nested instrumentor pair above counts
                # once. It is still a span in the waterfall if anything else is
                # under it; it just is not an llm_call.
                model = None

            if model:
                # The call's content, from its wrapper when its own span has none.
                wrapper_attrs = content_from_wrapper.get(span_id_str or "")
                if wrapper_attrs is not None:
                    attrs = _with_content_from(attrs, wrapper_attrs)
                # This is an LLM call — create LlmCallRecord
                llm_call = self._make_llm_call(
                    attrs, name, model, started_at, ended_at, otel_span,
                    span_uuid=span_uuid, agent_name=agent_name,
                )
                # A later turn of an Anthropic message thread sent only what was new;
                # what the model was given is the thread so far.
                thread_input, thread_record = _thread_input(attrs)
                if thread_input is not None:
                    llm_call.rendered_input = thread_input
                if failure and not llm_call.output:
                    llm_call.output = {"error": failure}
                llm_calls.append(llm_call)
                if name != _RESPONSES_API_SPAN and _streamed_without_usage(attrs, llm_call):
                    _say_streams_need_usage()

                # Harvest tools for manifest auto-detection. Frameworks that
                # inline tool calls in the LLM span (OpenInference — CrewAI,
                # LlamaIndex, …) emit no dedicated tool spans, so the tools
                # actually invoked live here.
                for_the_answer = _made_up_for_the_answer(attrs)
                for tc in llm_call.tool_calls if not inside_a_tool else ():
                    if tc.tool_name not in for_the_answer:
                        seen_tools["called"].setdefault(tc.tool_name, {"name": tc.tool_name})
                asked_for = [(call_id or part_name, tc) for tc, (part_name, call_id)
                             in zip(llm_call.tool_calls, _tool_call_ids(attrs)) if tc.tool_name == part_name]
                requested_calls.update(asked_for)
                tool_turns.append(_ToolTurn(span_id_str, started_at, ended_at, asked_for, _tool_results(attrs)))

                # What this call says about the run and its agent, read below.
                calls.append(_ModelCall(
                    its_own=its_own,
                    inside_a_tool=inside_a_tool,
                    question=_question(attrs, llm_call.rendered_input),
                    answer=_answer(attrs),
                    asked_for_a_tool=bool(llm_call.tool_calls),
                    model={
                        "provider": llm_call.provider,
                        "model": _asked_model(attrs) or model,
                        "temperature": llm_call.temperature,
                        "max_tokens": llm_call.max_output_tokens,
                    },
                    prompt=_extract_system_prompt(attrs),
                ))

                # Also create a wrapper TraceSpan
                trace_span = TraceSpan(
                    id=span_uuid,
                    parent_span_id=parent_uuid,
                    span_type=SpanType.LLM,
                    name=f"llm:{model}",
                    attributes={**_exported_attributes(otel_span), **thread_record},
                    status=llm_call.status,
                    started_at=started_at,
                    ended_at=ended_at,
                    input_preview=_preview_from_attrs(attrs, "input"),
                    output_preview=_preview_from_attrs(attrs, "output"),
                )
                trace_spans.append(trace_span)
            else:
                # Non-LLM span — classify by name/kind
                span_type = (SpanType.OTHER if _is_anthropic_token_count(otel_span)
                             or _is_openai_non_call(otel_span, attrs) else _classify_span(name, attrs))

                # A tool's step goes by the tool's own name, and so does the tool in the
                # version: that is how anybody can tell which runs used it. Spans are named
                # after the operation: "execute_tool refund", "refund.run".
                if span_type == SpanType.TOOL:
                    name = str(attrs.get("gen_ai.tool.name") or attrs.get("tool.name") or name)
                    if not inside_a_tool:
                        seen_tools["called"].setdefault(name, {"name": name})
                    if _runs_a_tool(attrs):
                        frameworks_tools.add(span_uuid)
                    call_id = attrs.get("gen_ai.tool.call.id")
                    if call_id and "gen_ai.tool.call.result" in attrs:
                        tool_outcomes.append(
                            (str(call_id), attrs["gen_ai.tool.call.result"], span_status)
                        )
                    elif call_id and span_status == Status.ERROR:
                        ended_the_run.append((str(call_id), failure))
                elif its_own and _runs_an_agent(attrs):
                    asked["agent"] = _question(attrs) or asked.get("agent")
                    answered["agent"] = _answer(attrs) or answered.get("agent")

                if span_id_str in told_twice:
                    continue
                trace_span = TraceSpan(
                    id=span_uuid,
                    parent_span_id=parent_uuid,
                    span_type=span_type,
                    name=name,
                    attributes=_exported_attributes(otel_span),
                    status=span_status,
                    started_at=started_at,
                    ended_at=ended_at,
                    input_preview=_preview_from_attrs(attrs, "input"),
                    output_preview=_preview_from_attrs(attrs, "output") or failure,
                )
                trace_spans.append(trace_span)

        for inside, step in logged:
            step.parent_span_id = span_uuids.get(inside) if inside else None
            seen_tools["called"].setdefault(step.name, {"name": step.name})
            trace_spans.append(step)

        # CrewAI runs "Search the web" for what its model was offered, and asked for, as "search_the_web".
        # The version and the calls say the second, so the step does too.
        said = {*seen_tools["offered"], *(tc.tool_name for call in llm_calls for tc in call.tool_calls)}
        for step in trace_spans:
            same = [each for each in said if _letters(each) == _letters(step.name)] if step.span_type == SpanType.TOOL else []
            if step.name not in said and len(same) == 1:
                seen_tools["called"].pop(step.name, None)
                step.name = same[0]

        for call_id, outcome, outcome_status in tool_outcomes:
            record = requested_calls.get(call_id)
            if record is not None:
                text = outcome if isinstance(outcome, str) else str(outcome)
                record.result = text[:_TOOL_RESULT_MAX_CHARS]
                record.status = outcome_status

        # What the program's own loop ran: finished on the call that asked, and a step of the run.
        answered_calls = _answered_calls(tool_turns)
        for call in answered_calls:
            if call.record.status == Status.RUNNING and call.record.result is None:
                call.record.result = call.text[:_TOOL_RESULT_MAX_CHARS]
                call.record.status = Status.ERROR if call.failed else Status.SUCCESS
        for call_id, failure in ended_the_run:
            record = requested_calls.get(call_id)
            if record is not None and record.status == Status.RUNNING:
                record.status, record.result = Status.ERROR, failure
        tool_steps = [step for step in trace_spans if step.span_type == SpanType.TOOL]
        for i, (call, step) in enumerate(_their_steps(answered_calls, tool_steps, frameworks_tools)):
            given = json.dumps(call.record.args, ensure_ascii=False, default=str)[:200]
            if step is not None:
                # The Anthropic SDK's own tool runner records that a tool ran, and nothing it said.
                step.input_preview = step.input_preview or given
                step.output_preview = step.output_preview or call.text[:200] or None
                if step.status == Status.ERROR:
                    # The framework saw it fail. How its words read ("Error executing tool: …") is a guess.
                    call.record.status = Status.ERROR
                continue
            if call.record.tool_name in OWN_TOOLS:
                continue  # the run says which skills it loaded
            parent_id = _get_parent_span_id(by_id.get(call.asked.span_id))
            while parent_id in wrapper_llm_span_ids:
                parent_id = _get_parent_span_id(by_id.get(parent_id))
            # When it ran isn't known, only that it did between the two model calls. So it is put
            # right after the one that asked, and takes no time: the app says "not timed".
            at = (call.asked.ended_at or call.told.started_at) + timedelta(microseconds=i)
            trace_spans.append(TraceSpan(
                id=uuid4(),
                parent_span_id=span_uuids.get(parent_id) if parent_id else None,
                span_type=SpanType.TOOL,
                name=call.record.tool_name,
                attributes={"gen_ai.tool.call.id": call.call_id} if call.call_id != call.record.tool_name else {},
                status=Status.ERROR if call.failed else Status.SUCCESS,
                started_at=at,
                ended_at=at,
                input_preview=given,
                output_preview=call.text[:200],
            ))

        if not trace_spans and not llm_calls:
            return None

        # The run is described by what its own agent asked a model, and only a run that has no
        # such call by what others asked. The question is the first call's, the answer the last
        # one's: a conversation handed to another agent ends there, so that one's counts too. A run
        # that failed after its model asked for a tool has no answer.
        own = [call for call in calls if call.its_own] or calls
        answers = [call.answer for call in ([c for c in calls if not c.inside_a_tool] or calls)
                   if call.answer and not (call.asked_for_a_tool and trace_status == Status.ERROR)]
        user_input = (
            asked.get("top")
            or next((call.question for call in own if call.question), None)
            or asked.get("agent")
        )
        final_output = answered.get("top") or answered.get("agent") or (answers[-1] if answers else None)
        # The FIRST system prompt: it's the RENDERED one, so taking a later (dynamically-built)
        # one would flip the manifest hash mid-trace. Pass an explicit static template via
        # instrument(prompts=...) to override.
        prompt = next((call.prompt for call in own if call.prompt), None)
        seen_model = own[0].model if own else None
        seen_prompts = {"system": prompt} if prompt else {}

        # No prompt-matching here. Inferring the offered/delivered rungs is
        # done by `_infer_skill_rungs` in the caller, STRICTLY AFTER the run's
        # skill rail is merged — this method returns before the rail is popped,
        # and the merge assigns `skills_delivered` outright, so anything
        # written from in here would be silently discarded on every run that
        # had a rail. `active_skills` below therefore holds only what a
        # `decimal.active_skills` span attribute explicitly declared.

        # Build active_skills list
        active_skills_list: List[Dict[str, Any]] = []
        for sname, shash in active_skills.items():
            entry: Dict[str, Any] = {"name": sname}
            if shash:
                entry["hash"] = shash
            active_skills_list.append(entry)

        now = datetime.now(timezone.utc)

        return RunTrace(
            id=uuid4(),
            agent_name=agent_name or "otel-agent",
            status=trace_status,
            source_type=source_of_a_run(),
            started_at=root_started or now,
            ended_at=root_ended or now,
            user_input_preview=user_input,
            final_output_preview=final_output[:200] if final_output else None,
            final_output=final_output,
            error_message=error_message,
            spans=trace_spans,
            llm_calls=llm_calls,
            active_skills=active_skills_list,
            # Stamped by _finalize_trace once the manifest for this agent has
            # been registered — the caller knows the agent name by then.
            manifest_id=None,
        ), seen_model, seen_tools, seen_prompts

    def _make_llm_call(
        self,
        attrs: Dict[str, Any],
        name: str,
        model: str,
        started_at: Optional[datetime],
        ended_at: Optional[datetime],
        otel_span: Any,
        span_uuid: Optional[Any] = None,
        agent_name: Optional[str] = None,
    ) -> LlmCallRecord:
        """Build an LlmCallRecord from OTEL span attributes.

        ``span_uuid`` is the id of the :class:`TraceSpan` this call is the
        wrapper for, so a consumer can put the call back where it happened in
        the waterfall instead of guessing by timestamp. ``agent_name`` is the
        name the enclosing trace resolved to, so a call cannot claim a
        different agent than the trace it is part of.
        """
        provider = _get_first(attrs, _GENAI_SYSTEM, *_ALT_PROVIDER_KEYS)
        if not provider:
            provider = _infer_provider(model)

        temperature = _get_float(attrs, _GENAI_TEMPERATURE)
        max_tokens = _get_int(attrs, _GENAI_MAX_TOKENS)
        input_tokens = _get_int(
            attrs, _GENAI_INPUT_TOKENS, *_ALT_INPUT_TOKEN_KEYS
        )
        output_tokens = _get_int(
            attrs, _GENAI_OUTPUT_TOKENS, *_ALT_OUTPUT_TOKEN_KEYS
        )
        # Absent attribute → None ("the instrumentor never reported it"),
        # a reported 0 → 0 ("reported, and the cache was cold"). `_get_int`
        # keys off `is not None`, not truthiness, so the zero survives.
        cache_read_tokens = _get_int(attrs, *_CACHE_READ_TOKEN_KEYS)
        cache_creation_tokens = _get_int(attrs, *_CACHE_CREATION_TOKEN_KEYS)
        input_tokens, cache_read_tokens, cache_creation_tokens = split_cached_input(
            model, input_tokens, cache_read_tokens, cache_creation_tokens)

        latency_ms = None
        if started_at and ended_at:
            latency_ms = int((ended_at - started_at).total_seconds() * 1000)

        # Check for errors
        status = _status_of(otel_span)
        finish_reason = FinishReason.ERROR if status == Status.ERROR else FinishReason.STOP

        # Try to extract finish reason from attributes
        finish_reasons = attrs.get(_GENAI_FINISH_REASON)
        if not finish_reasons:
            for _k in _ALT_FINISH_REASON_KEYS:
                if attrs.get(_k):
                    finish_reasons = attrs[_k]
                    break
        if finish_reasons:
            if isinstance(finish_reasons, (list, tuple)) and finish_reasons:
                fr_str = str(finish_reasons[0]).lower()
            else:
                fr_str = str(finish_reasons).lower()
            if "stop" in fr_str:
                finish_reason = FinishReason.STOP
            elif "length" in fr_str or "max" in fr_str:
                finish_reason = FinishReason.LENGTH
            elif "tool" in fr_str or "function" in fr_str:
                finish_reason = FinishReason.TOOL_CALLS

        return LlmCallRecord(
            id=uuid4(),
            span_id=span_uuid,
            agent_name=agent_name or self.default_agent_name,
            provider=provider,
            model_name=model,
            temperature=temperature,
            max_output_tokens=max_tokens,
            # The FULL rendered request/response, not the 200-char previews —
            # these are what SFT derivation reads.
            rendered_input=_rendered_input_from_attrs(attrs),
            output=_output_message_from_attrs(attrs),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            status=status,
            started_at=started_at,
            ended_at=ended_at,
            tool_calls=_extract_tool_calls(attrs),
        )

    def _send(self, trace: RunTrace) -> None:
        """Send a trace via the background sender.

        A trace with no manifest id is one whose registration just failed. It is
        HELD: the sender re-registers on its own ladder and posts the trace under
        the id the platform stored, or not at all
        (`_config.submit_trace_pending_manifest`).
        """
        from . import _config

        if not _config._is_enabled():
            return

        try:
            client = _config._get_client()
            if trace.manifest_id is None:
                # The key `_finalize_trace` registered it under.
                agent = trace.agent_name or "otel-agent"
                _config.submit_trace_pending_manifest(
                    client, trace, lambda: self._manifests.reregister_refused(agent)
                )
            else:
                _submit_or_send_inline(client, trace)
            logger.debug(
                "Queued OTEL trace %s (%d spans, %d llm_calls, manifest=%s) for agent %s",
                trace.id,
                len(trace.spans),
                len(trace.llm_calls),
                trace.manifest_id or "none",
                trace.agent_name,
            )
        except Exception:
            logger.exception("Failed to queue OTEL trace %s", trace.id)

    def _maybe_register_manifest(
        self,
        agent_name: str,
        seen_model: Optional[Dict[str, Any]],
        seen_tools: Dict[str, Dict[str, Dict[str, Any]]],
        seen_prompts: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """Fold this trace's observations into the agent's manifest.

        Returns the manifest id to stamp on the trace, or None when the
        registration failed (the trace is then held; see :meth:`_send`). Always
        registers something — a run that observed nothing still needs an id or
        the backend rejects its trace. Delegates to :class:`_ManifestRegistry`,
        which owns the accumulate-never-shrink rules.
        """
        return self._manifests.manifest_id_for(
            agent_name,
            model=seen_model,
            tools=seen_tools,
            # An explicit static template (instrument(prompts=...)) wins over
            # the auto-harvested rendered prompt — see the rendered-vs-template
            # note in _assemble_trace; the registry applies that precedence.
            prompts=seen_prompts,
        )


# ── Utilities ──────────────────────────────────────────────


def _submit_or_send_inline(client: Any, trace: RunTrace) -> None:
    """Queue a trace on the background sender, falling back to a direct POST.

    The background sender is a ``ThreadPoolExecutor``, and CPython runs
    ``threading._shutdown()`` — which is where the executor's own exit hook
    refuses further work — BEFORE ordinary ``atexit`` callbacks. So any flush
    that happens from a plain ``atexit`` handler (a user's own
    ``TracerProvider``, which defaults to ``shutdown_on_exit=True``) hits
    ``RuntimeError: cannot schedule new futures after interpreter shutdown``
    and the trace is lost. :func:`_register_flush_atexit` moves our own
    provider's flush earlier; this covers the paths we don't own by sending
    the trace on the calling thread instead of dropping it.
    """
    from . import _config

    try:
        _config._sender.submit(client.ingest_trace, trace)
        return
    except RuntimeError:
        logger.debug(
            "Background sender unavailable (interpreter shutting down) — "
            "sending trace %s inline", trace.id,
        )
    try:
        client.ingest_trace(trace)
    except Exception as exc:
        _config._sender._record_failure(exc, str(trace.id))
        raise
    _config._sender._record_success()


#: Every provider :func:`instrument` built, so :func:`flush_installed` can export what they
#: still hold. A framework traced only through OTel (Strands, Microsoft Agent Framework,
#: the Pydantic AI harness) queues a run's spans in a ``BatchSpanProcessor``; until they
#: are exported there is no trace for ``decimalai.flush()`` to send.
_installed_providers: List[Any] = []
_installed_providers_lock = threading.Lock()
#: How long :func:`flush_installed` waits for the export, as CrewAI's flush does.
_FLUSH_TIMEOUT_S = 5.0


def flush_installed(timeout_s: Optional[float] = None) -> bool:
    """Export the spans the providers :func:`instrument` built still hold. True if it
    finished within ``timeout_s``.

    Bounded the way ``decimalai.crewai._flush_tracing`` is, and for the same reasons: the
    SDK's ``force_flush`` cannot bound itself, and an unbounded wait would deadlock a flush
    called while the export lock is held on this thread. Past the bound the export carries
    on in the background. Never raises.
    """
    if timeout_s is None:
        timeout_s = _FLUSH_TIMEOUT_S
    with _installed_providers_lock:
        providers = list(_installed_providers)
    if not providers:
        return True
    done = threading.Event()
    budget_ms = max(1, int(timeout_s * 1000))

    def _export() -> None:
        try:
            for provider in providers:
                try:
                    provider.force_flush(budget_ms)
                except Exception:  # noqa: BLE001
                    logger.debug("OTel tracer provider flush failed", exc_info=True)
        finally:
            done.set()

    try:
        threading.Thread(target=_export, name="decimalai-otel-flush", daemon=True).start()
    except RuntimeError:
        # The interpreter is shutting down; _register_flush_atexit's hook flushes them.
        return False
    if done.wait(timeout_s):
        return True
    logger.warning(
        "decimalai.flush(): the OTel trace pipeline did not finish exporting within "
        "%.0fs. The export continues in the background and the trace is still sent "
        "when it completes.", timeout_s)
    return False


def _register_flush_atexit(provider: Any) -> None:
    """Flush ``provider`` early enough that the background sender is still alive.

    ``TracerProvider(shutdown_on_exit=True)`` registers its shutdown as an
    ordinary ``atexit`` callback, and those run AFTER
    ``threading._shutdown()`` has already stopped the thread pool the SDK
    sends on — so a plain script (no explicit ``flush()``) exported zero
    traces on the whole community rail. ``threading._register_atexit`` runs
    during ``threading._shutdown()``, in reverse registration order, so a hook
    registered here runs before the pool's own — the flush lands while it can
    still be queued and drained.

    Falls back to plain ``atexit`` on a runtime without the private hook; the
    inline-send fallback in :func:`_submit_or_send_inline` still saves the
    trace there.
    """
    import atexit

    def _flush() -> None:
        try:
            provider.shutdown()
        except Exception:  # pragma: no cover - never crash on the way out
            logger.debug("TracerProvider shutdown failed", exc_info=True)

    register = getattr(threading, "_register_atexit", None)
    if register is not None:
        register(_flush)
    else:  # pragma: no cover - CPython < 3.9 / alternative runtimes
        atexit.register(_flush)


def _get_trace_id(span: Any) -> int:
    """Extract the trace_id from an OTEL span as int."""
    ctx = getattr(span, "context", None)
    if ctx:
        return getattr(ctx, "trace_id", 0)
    return 0


def _get_span_id(span: Any) -> Optional[str]:
    """Extract span_id as a hex string."""
    ctx = getattr(span, "context", None)
    if ctx:
        sid = getattr(ctx, "span_id", None)
        if sid is not None:
            return format(sid, "016x")
    return None


def _get_parent_span_id(span: Any) -> Optional[str]:
    """Extract parent span_id as a hex string, or None for root."""
    parent = getattr(span, "parent", None)
    if parent:
        sid = getattr(parent, "span_id", None)
        if sid is not None and sid != 0:
            return format(sid, "016x")
    return None


def _get_span_name(span: Any) -> str:
    """Extract the span name."""
    return getattr(span, "name", "unknown") or "unknown"


def _status_of(span: Any) -> Status:
    status_code = getattr(getattr(span, "status", None), "status_code", None)
    return Status.ERROR if "ERROR" in str(status_code) else Status.SUCCESS


def _why_it_failed(span: Any) -> Optional[str]:
    """What ended a failed step: its status's own words, else the exception it recorded."""
    said = getattr(getattr(span, "status", None), "description", None)
    if not isinstance(said, str) or not said.strip():
        said = next((": ".join(str(attrs[key]) for key in ("exception.type", "exception.message") if attrs.get(key))
                     for event in getattr(span, "events", None) or () if getattr(event, "name", None) == "exception"
                     for attrs in [_get_attributes(event)]), None)
    return said[:2000] if said else None


def _get_attributes(span: Any) -> Dict[str, Any]:
    """Extract attributes dict from an OTEL span."""
    attrs = getattr(span, "attributes", None)
    if attrs is None:
        return {}
    if isinstance(attrs, dict):
        return attrs
    # BoundedAttributes or similar — convert to dict
    try:
        return dict(attrs)
    except Exception:
        return {}


def _extract_service_name(span: Any) -> Optional[str]:
    """Extract service.name from the span's resource."""
    resource = getattr(span, "resource", None)
    if resource:
        res_attrs = getattr(resource, "attributes", {})
        if isinstance(res_attrs, dict):
            return res_attrs.get("service.name")
        try:
            return dict(res_attrs).get("service.name")
        except Exception:
            pass
    return None


def _ns_to_datetime(ns: Optional[int]) -> Optional[datetime]:
    """Convert nanosecond timestamp to datetime."""
    if ns is None or ns == 0:
        return None
    try:
        return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _get_first(attrs: Dict[str, Any], *keys: str) -> Optional[str]:
    """Return the first non-None value for the given keys."""
    for key in keys:
        val = attrs.get(key)
        if val is not None:
            return str(val)
    return None


def _model_called(span: Any, attrs: Dict[str, Any]) -> Optional[str]:
    """The model ``span`` is a call to. None for a step that is no call to a model.

    An explicit non-LLM ``gen_ai.operation.name`` wins over the model attribute, see
    ``_NON_LLM_OPERATIONS``. The model is the one that answered, where one did: OpenInference's
    spans of OpenAI's chat API name none after a call that failed, only the one asked for.

    Only a step that failed goes by the model it asked for. OpenInference labels every request of
    the OpenAI client "LLM", and one that went well without a model answering is no call to a model:
    a moderation check, text to speech, or the free count of a prompt's tokens that CrewAI makes.
    """
    operation = str(attrs.get("gen_ai.operation.name") or "").lower()
    if operation in _NON_LLM_OPERATIONS or _is_anthropic_sdk_non_call(span, operation):
        return None
    model = _get_first(attrs, _GENAI_MODEL, *_ALT_MODEL_KEYS)
    if (model is None and _status_of(span) == Status.ERROR
            and str(attrs.get("openinference.span.kind") or "").upper() == "LLM"):
        model = _asked_model(attrs)
    return model


def _streamed_without_usage(attrs: Dict[str, Any], call: LlmCallRecord) -> bool:
    """Whether ``call`` is an OpenAI Chat Completions stream that ended with no token counts.

    OpenAI sends them only when the request asks, with ``stream_options={"include_usage": True}``.
    One that asked and still got none is a server that doesn't count, which no option fixes.
    """
    if call.input_tokens is not None or call.output_tokens is not None or call.status == Status.ERROR:
        return False
    if str(call.provider or "").lower() != "openai":
        return False
    asked = _from_json(attrs.get("llm.invocation_parameters"))
    if not isinstance(asked, dict) or asked.get("stream") is not True:
        return False
    options = asked.get("stream_options")
    return not (isinstance(options, dict) and options.get("include_usage"))


#: OpenInference's name for a Responses API call. It counts its tokens without being asked, so a stream
#: with none was left before its end, and OpenAI refuses a request that has the option.
_RESPONSES_API_SPAN = "Response"

_told_about_stream_usage = False


def _say_streams_need_usage() -> None:
    """Once per process: why a streamed run shows no tokens and no cost, and the fix."""
    global _told_about_stream_usage
    if _told_about_stream_usage:
        return
    _told_about_stream_usage = True
    logger.warning(
        "decimalai: a streamed OpenAI call ended without token counts, so its run shows no tokens "
        "and no cost. OpenAI sends them when you ask: add stream_options={\"include_usage\": True} "
        "to the call. (Said once.)")


def _asked_model(attrs: Dict[str, Any]) -> Optional[str]:
    """The model the agent asked for, where its span says so.

    A provider answers with the build it ran, ``gpt-4o-mini-2024-07-18`` for ``gpt-4o-mini``. A run's call
    keeps that name. The agent's version holds what its code says, as CI registers it: the provider's
    next build is no change of the agent.
    """
    asked = _get_first(attrs, _GENAI_MODEL, "llm.request.model_name", _DECIMAL_ASKED_MODEL)
    if asked:
        return asked
    try:
        asked = json.loads(attrs.get("llm.invocation_parameters") or "{}").get("model")
    except (ValueError, TypeError, AttributeError):
        return None
    return asked if isinstance(asked, str) else None


def _get_int(attrs: Dict[str, Any], *keys: str) -> Optional[int]:
    """Return the first non-None integer value for the given keys."""
    for key in keys:
        val = attrs.get(key)
        if val is not None:
            try:
                return int(val)
            except (ValueError, TypeError):
                pass
    return None


def _get_float(attrs: Dict[str, Any], *keys: str) -> Optional[float]:
    """Return the first non-None float value for the given keys."""
    for key in keys:
        val = attrs.get(key)
        if val is not None:
            try:
                return float(val)
            except (ValueError, TypeError):
                pass
    return None


# OpenInference inlines tool calls inside LLM message attributes rather than
# emitting dedicated tool spans, so they must be harvested from the LLM span.
_OI_TOOLCALL_NAME_RE = re.compile(
    r"^llm\.output_messages\.(\d+)\.message\.tool_calls\.(\d+)\.tool_call\.function\.name$"
)
_OI_TOOLCALL_ARGS_RE = re.compile(
    r"^llm\.output_messages\.(\d+)\.message\.tool_calls\.(\d+)\.tool_call\.function\.arguments$"
)
_OI_TOOLCALL_ID_RE = re.compile(
    r"^llm\.output_messages\.(\d+)\.message\.tool_calls\.(\d+)\.tool_call\.id$"
)


def _semconv_tool_calls(attrs: Dict[str, Any]) -> List[ToolCallRecord]:
    """Tool calls carried as ``tool_call`` parts in ``gen_ai.output.messages``.

    The GenAI-semconv counterpart of the OpenInference indexed keys below —
    without it an AG2 assistant turn's tool calls reached neither
    ``LlmCallRecord.tool_calls`` nor the manifest's tool registry.
    """
    records: List[ToolCallRecord] = []
    raw = attrs.get("gen_ai.output.messages")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return records
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return records
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        for part in entry.get("parts") or ():
            if not isinstance(part, dict) or part.get("type") != "tool_call":
                continue
            name = part.get("name")
            if not name:
                continue
            args = part.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, TypeError):
                    args = {"raw": args}
            records.append(
                ToolCallRecord(
                    # The outcome is NOT observed here. These records are read
                    # off the LLM span, which the instrumentor emits when the
                    # model REQUESTS a tool — before the tool runs, and carrying
                    # no result. ToolCallRecord defaults to SUCCESS, so leaving
                    # it produced "this tool ran and succeeded" for a call that
                    # may never have executed or may have raised. RUNNING is the
                    # honest state for "requested, outcome unseen"; a rail that
                    # genuinely observes the result sets SUCCESS or ERROR.
                    tool_name=str(name),
                    status=Status.RUNNING,
                    args=args if isinstance(args, dict) else {},
                )
            )
    return records


#: A joined tool result is kept up to this many characters, as the ADK adapter keeps one.
_TOOL_RESULT_MAX_CHARS = 2000


def _semconv_tool_call_ids(attrs: Dict[str, Any]) -> List[tuple]:
    """``(name, call id)`` of each ``tool_call`` part :func:`_semconv_tool_calls` reads,
    in the same order, so the two zip."""
    raw = attrs.get("gen_ai.output.messages")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[tuple] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        for part in entry.get("parts") or ():
            if isinstance(part, dict) and part.get("type") == "tool_call" and part.get("name"):
                call_id = part.get("id")
                out.append((str(part["name"]), str(call_id) if call_id else None))
    return out


def _extract_tool_calls(attrs: Dict[str, Any]) -> List[ToolCallRecord]:
    """Pull tool calls the model made in this step from OpenInference
    ``llm.output_messages.*.message.tool_calls.*`` attributes, or from the
    GenAI-semconv ``gen_ai.output.messages`` array."""
    return [record for record, _ in _openinference_tool_calls(attrs)] or _semconv_tool_calls(attrs)


def _tool_call_ids(attrs: Dict[str, Any]) -> List[tuple]:
    """``(name, call id)`` of each call :func:`_extract_tool_calls` reads, in the same order."""
    return ([(record.tool_name, call_id) for record, call_id in _openinference_tool_calls(attrs)]
            or _semconv_tool_call_ids(attrs))


def _openinference_tool_calls(attrs: Dict[str, Any]) -> List[Tuple[ToolCallRecord, Optional[str]]]:
    found: Dict[tuple, Dict[str, Any]] = {}
    for key, val in attrs.items():
        if not key.startswith("llm.output_messages."):
            continue
        m = _OI_TOOLCALL_NAME_RE.match(key)
        if m:
            found.setdefault(m.groups(), {})["name"] = str(val)
            continue
        m = _OI_TOOLCALL_ARGS_RE.match(key)
        if m:
            found.setdefault(m.groups(), {})["args"] = val
            continue
        m = _OI_TOOLCALL_ID_RE.match(key)
        if m and val:
            found.setdefault(m.groups(), {})["id"] = str(val)
    records: List[Tuple[ToolCallRecord, Optional[str]]] = []
    for _, info in sorted(found.items()):
        name = info.get("name")
        if not name:
            continue
        args = info.get("args")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, TypeError):
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        # Requested, not observed — see the note on the sibling extractor above.
        records.append((ToolCallRecord(tool_name=name, status=Status.RUNNING, args=args), info.get("id")))
    return records


# ── What an agent's own tools gave back ───────────────────────
# A loop written on a provider's client runs its tools itself, so nothing records them: the run
# had the model's calls and none of the tools between them. The model's next request says what
# each one gave back, under the id the model asked with.

#: How a failure reads when only the text can say so. OpenAI's API has no field for it, and
#: Anthropic's ``is_error`` is optional.
_FAILED_TEXT_RE = re.compile(
    r"""\s*(?:Traceback\ \(most\ recent\ call\ last\)
          |(?:[A-Za-z_][\w.]*)?(?:Error|ERROR|Exception)\s*[:(]
          |\{\s*["']error["']\s*:(?!\s*(?:null|None|false|False|0\b|""|''|\{\s*\}|\[\s*\])))""", re.VERBOSE)


def _tool_results(attrs: Dict[str, Any]) -> Dict[str, List[Tuple[str, bool]]]:
    """``{call id: [(what the tool gave back, whether it failed)]}`` of the results a request carries.

    OpenInference gives a Chat ``tool`` message, a Responses ``function_call_output``, an Anthropic
    ``tool_result`` and a Gemini ``function_response`` one form: a message with a ``tool_call_id``.
    Gemini's has the tool's name too, and its results are here under that as well: the call that
    asked is recorded without an id. Only the request as sent has Anthropic's ``is_error``, and
    older instrumentors kept the last of a message's results.
    """
    found: List[Tuple[str, Any, Any]] = []
    for key, role in attrs.items():
        if not (key.startswith("llm.input_messages.") and key.endswith(".message.role")):
            continue
        message = key[:-len("role")]
        told_as = [attrs.get(f"{message}tool_call_id"), attrs.get(f"{message}name") if role == "tool" else None]
        if not any(told_as):
            continue
        content = attrs.get(f"{message}content")
        if content is None:
            parts = (attrs.get(f"{message}contents.{i}.message_content.text") for i in itertools.count())
            content = "".join(str(part) for part in itertools.takewhile(lambda part: part is not None, parts))
        found += [(str(call), content, None) for call in told_as if call]
    request = attrs.get("input.value")
    if isinstance(request, str) and '"tool_use_id"' in request and (
            '"is_error"' in request or request.count('"tool_use_id"') > len(found)):
        found = _anthropic_results(request) or found
    results: Dict[str, List[Tuple[str, bool]]] = {}
    for call_id, content, is_error in found:
        text = _text_of_blocks(content)
        failed = is_error if isinstance(is_error, bool) else bool(_FAILED_TEXT_RE.match(text))
        results.setdefault(call_id, []).append((text, failed))
    return results


def _text_of_blocks(content: Any) -> str:
    """The words of a result given as a list of content blocks, or as that list's JSON. Any other as it is."""
    text = content if isinstance(content, str) else "" if content is None else json.dumps(content, default=str)
    blocks = _from_json(text) if text.startswith("[{") else None
    if not isinstance(blocks, list) or not all(isinstance(block, dict) and "type" in block for block in blocks):
        return text
    words = [block["text"] for block in blocks if isinstance(block.get("text"), str)]
    return "\n".join(words) or text


def _anthropic_results(request: str) -> List[Tuple[str, Any, Any]]:
    """``(tool_use_id, content, is_error)`` of each ``tool_result`` in a Messages request, as sent."""
    sent = _from_json(request)
    messages = sent.get("messages") if isinstance(sent, dict) else None
    contents = [message.get("content") for message in messages if isinstance(message, dict)
                ] if isinstance(messages, list) else []
    return [(str(block["tool_use_id"]), block.get("content"), block.get("is_error"))
            for content in contents if isinstance(content, list)
            for block in content if isinstance(block, dict) and block.get("tool_use_id")]


class _ToolTurn(NamedTuple):
    """One call to a model: the tools it asked for, and what it was told tools gave back."""

    span_id: Optional[str]
    started_at: Optional[datetime]
    ended_at: Optional[datetime]
    asked: List[Tuple[str, ToolCallRecord]]
    told: Dict[str, List[Tuple[str, bool]]]


class _AnsweredCall(NamedTuple):
    """A tool a model asked for, and the later call to a model that was told what it gave back."""

    call_id: str
    record: ToolCallRecord
    asked: _ToolTurn
    told: _ToolTurn
    text: str
    failed: bool


def _answered_calls(turns: List[_ToolTurn]) -> List[_AnsweredCall]:
    """Each tool call of these model calls whose result a later one carries, once.

    A request also carries the conversation so far: a result whose call isn't open here belongs to
    an earlier turn, which has it already. Some servers number their calls afresh on every reply, so
    of several results under one id it is the last that answers.
    """
    answered: List[_AnsweredCall] = []
    waiting: Dict[str, List[Tuple[_ToolTurn, ToolCallRecord]]] = {}
    for turn in sorted((turn for turn in turns if turn.started_at), key=lambda turn: turn.started_at or 0):
        for call_id, results in turn.told.items():
            asks = waiting.pop(call_id, [])
            for (asked, record), (text, failed) in zip(asks, results[-len(asks):] if asks else ()):
                answered.append(_AnsweredCall(call_id, record, asked, turn, text, failed))
        for call_id, record in turn.asked:
            waiting.setdefault(call_id, []).append((turn, record))
    return answered


def _their_steps(
    calls: List[_AnsweredCall], steps: List[TraceSpan], frameworks: Set[Any],
) -> List[Tuple[_AnsweredCall, Optional[TraceSpan]]]:
    """Each answered call with the one of the run's tool ``steps`` that is about it, None when none is.

    A framework records its own tools, and a program may log one. A step is a call's when it has the
    call's id, or the tool's name and a time between the two model calls. ``frameworks`` are the ids
    of the steps a framework recorded: one of those there under another name is still the call's.
    """
    found: List[Optional[TraceSpan]] = [None] * len(calls)
    free = list(steps)

    def between(call: _AnsweredCall, step: TraceSpan) -> bool:
        return bool(step.started_at and step.ended_at
                    and call.asked.started_at <= step.ended_at and step.started_at <= call.told.started_at)

    for is_its_step in (
        lambda call, step: call.call_id == str(step.attributes.get("gen_ai.tool.call.id")),
        lambda call, step: _letters(call.record.tool_name) == _letters(step.name) and between(call, step),
        lambda call, step: step.id in frameworks and between(call, step),
    ):
        for i, call in enumerate(calls):
            step = None if found[i] else next((step for step in free if is_its_step(call, step)), None)
            if step is not None:
                found[i] = step
                free.remove(step)
    return list(zip(calls, found))


def _tools_offered(attrs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The tools a span says its model was given: the agent's, as ``tools_offered`` reads them.

    OpenInference writes one ``llm.tools.{i}.tool.json_schema`` per tool, each in the form its
    provider takes; the GenAI semconv (Pydantic AI) one list, ``gen_ai.tool.definitions``.
    """
    definitions: List[Any] = [
        _from_json(value) for key, value in attrs.items()
        if key.startswith("llm.tools.") and key.endswith(".tool.json_schema")
    ]
    listed = _from_json(attrs.get("gen_ai.tool.definitions"))
    if isinstance(listed, (list, tuple)):
        definitions += [_from_json(tool) for tool in listed]
    for_the_answer = _made_up_for_the_answer(attrs)
    return [tool for tool in tools_offered(definitions) if tool["name"] not in for_the_answer]


def _made_up_for_the_answer(attrs: Dict[str, Any]) -> List[Any]:
    """The tools that aren't the agent's: Pydantic AI has its model hand a typed answer over by calling one."""
    asked = _from_json(attrs.get("model_request_parameters"))
    made_up = asked.get("output_tools") if isinstance(asked, dict) else None
    return [tool.get("name") for tool in made_up if isinstance(tool, dict)] if isinstance(made_up, list) else []


def _from_json(value: Any) -> Any:
    """An attribute's value, read when it is JSON text. None when it can't be."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return None


class _ModelCall(NamedTuple):
    """What one call to a model says about the run it was made in, and about the run's agent."""

    its_own: bool  # made by the run's agent, not by another one it had at work
    inside_a_tool: bool
    question: Optional[str]
    answer: Optional[str]
    asked_for_a_tool: bool
    model: Dict[str, Any]
    prompt: Optional[str]


def _letters(name: str) -> str:
    """A tool's name without what a framework changes to make it fit for a model: spaces, signs, capitals."""
    return re.sub(r"[\W_]", "", name).lower()


def _runs_a_tool(attrs: Dict[str, Any]) -> bool:
    kind = str(attrs.get("openinference.span.kind") or attrs.get("gen_ai.operation.name") or "").lower()
    return "tool" in kind or bool(attrs.get("gen_ai.tool.name") or attrs.get("tool.name"))


def _runs_an_agent(attrs: Dict[str, Any]) -> bool:
    return "agent" in str(attrs.get("openinference.span.kind") or attrs.get("gen_ai.operation.name") or "").lower()


def _steps_of_others(by_id: Dict[Any, Any], model_calls: set) -> set:
    """The ids of the steps another agent took while the run's agent was at work.

    Those inside a tool, and those of an agent inside one that asks a model itself: it checks the
    question or the answer, or was handed the conversation. An agent's step without a call of its own
    only groups others, as a crew's or "Agent workflow" does.
    """
    agents: Dict[Any, List[Any]] = {}  # the agents a step is part of, innermost first
    for span_id in by_id:
        agents[span_id], seen, at = [], set(), span_id
        while at in by_id and at not in seen:
            seen.add(at)
            if _runs_an_agent(_get_attributes(by_id[at])):
                agents[span_id].append(at)
            at = _get_parent_span_id(by_id[at])
    asking = {agents[call][0] for call in model_calls if agents.get(call)}
    return {span_id for span_id, span in by_id.items()
            if _inside_a_tool(span, by_id) or asking.intersection(agents[span_id][1:])}


#: The errors after which Anthropic's library sends the whole conversation again by itself
#: (``ReplayErrorCode`` in its ``lib/threads/_thread_state.py``, read in 2.25.0). Only the first has
#: been seen in a real run.
_SENT_AGAIN_CODES = ("thread_not_found", "thread_already_continued", "thread_continue_in_flight")


def _sent_again(by_id: Dict[Any, Any], model_calls: set, others: set) -> set:
    """The ids of the calls that failed because Anthropic couldn't go on with the message thread, when a
    later call of the run's agent answered.

    It can happen after any tool, quick or slow. The Tool Runner sends the whole conversation again by
    itself, and the program gets its answer without hearing of it. Any other failed call still fails the
    run, and so does this one when no call after it answered. Known by the error's code: Anthropic says
    its words can change.
    """
    last_answer = max((getattr(by_id[call], "start_time", None) or 0 for call in model_calls - others
                       if _status_of(by_id[call]) != Status.ERROR), default=-1)
    again = set()
    for call in model_calls:
        # The SDK's own span of a call says only that it failed. OpenInference's, around it, says why.
        around = _get_parent_span_id(by_id[call])
        why = _why_it_failed(by_id[call]) or (_why_it_failed(by_id[around]) if around in model_calls else None)
        if any(code in (why or "") for code in _SENT_AGAIN_CODES) and (getattr(by_id[call], "end_time", None) or 0) <= last_answer:
            again.add(call)
    return again


def _inside_a_tool(span: Any, by_id: Dict[Any, Any]) -> bool:
    """Whether ``span`` was recorded while a tool of the agent ran.

    A model asked there is a sub-agent's, and so are its tools: whether a run gets to them
    depends on what it is asked. A run that is itself a tool (an MCP server's) is no such case.
    """
    above = by_id.get(_get_parent_span_id(span))
    for _ in by_id:
        if above is None:
            return False
        over = by_id.get(_get_parent_span_id(above))
        if over is not None and _runs_a_tool(_get_attributes(above)):
            return True
        above = over
    return False


# OpenInference carries the chat messages on the LLM span as
# llm.{input,output}_messages.{i}.message.role / .content — the same attribute
# namespace the inline tool calls above use (CrewAI, LlamaIndex/Phoenix, …).
# The GenAI semconv has an indexed spelling of its own
# (gen_ai.prompt.{i}.role / .content, gen_ai.completion.{i}...).
_MSG_KEY_RES = {
    "input": (
        # tool_call_id: a message answering a tool call. OpenInference's Anthropic
        # instrumentor records a tool_result as role "user" with it set.
        re.compile(r"^llm\.input_messages\.(\d+)\.message\.(role|content|tool_call_id)$"),
        re.compile(r"^gen_ai\.prompt\.(\d+)\.(role|content)$"),
    ),
    "output": (
        re.compile(r"^llm\.output_messages\.(\d+)\.message\.(role|content)$"),
        re.compile(r"^gen_ai\.completion\.(\d+)\.(role|content)$"),
    ),
}

#: How every key of a direction's messages starts, those below included.
_MSG_KEY_STARTS = {
    "input": ("llm.input_messages.", "gen_ai.prompt."),
    "output": ("llm.output_messages.", "gen_ai.completion."),
}

# A multi-part (multi-modal) OpenInference message puts its text under
# …{i}.message.contents.{j}.message_content.text instead of …{i}.message.content.
_MSG_PART_RES = {
    "input": re.compile(
        r"^llm\.input_messages\.(\d+)\.message\.contents\.(\d+)\.message_content\.text$"
    ),
    "output": re.compile(
        r"^llm\.output_messages\.(\d+)\.message\.contents\.(\d+)\.message_content\.text$"
    ),
}

# Every key in the indexed-message namespaces above, content and metadata
# alike. _content_from_attrs skips them: role and tool_call keys are metadata,
# and a substring scan would otherwise return the ROLE ("system"/"assistant")
# as the preview — the whole namespace belongs to _messages_from_attrs.
_INDEXED_MSG_NAMESPACE_RE = re.compile(
    r"^(llm\.(input|output)_messages|gen_ai\.(prompt|completion))\.\d+\."
)

_DEFAULT_ROLE = {"input": "user", "output": "assistant"}

# The tool calls a message made, which OpenInference records on the message itself
# (…{i}.message.tool_calls.{j}.tool_call.{id,function.name,function.arguments}) on a
# request's earlier turns as well as on the response. A Responses API ``function_call``
# item arrives as an assistant message carrying nothing else.
_MSG_TOOL_CALL_RES = {
    direction: re.compile(
        rf"^llm\.{direction}_messages\.(\d+)\.message\.tool_calls\.(\d+)\.tool_call\."
        r"(id|function\.name|function\.arguments)$"
    )
    for direction in ("input", "output")
}


def _chat_tool_calls(by_index: Dict[int, Dict[str, str]]) -> List[Dict[str, Any]]:
    """One message's tool calls, in the Chat Completions shape the trace view reads
    (``openai_agents`` records a reply's calls the same way). OpenInference leaves out
    the arguments of a call that has none, so they read ``{}``."""
    calls: List[Dict[str, Any]] = []
    for j in sorted(by_index):
        fields = by_index[j]
        name = fields.get("function.name")
        if not name:
            continue
        call: Dict[str, Any] = {"id": fields["id"]} if fields.get("id") else {}
        call["type"] = "function"
        call["function"] = {"name": name, "arguments": fields.get("function.arguments") or "{}"}
        calls.append(call)
    return calls

# Current GenAI semconv carries the whole conversation as ONE attribute holding
# a JSON array — `gen_ai.input.messages` / `gen_ai.output.messages`, each entry
# `{"role", "parts": [...]}` — rather than the indexed keys above. AG2 emits
# this shape (both the agent spans and, with capture_messages on, the chat
# span); reading only the indexed spelling made every AG2 preview the raw JSON.
_SEMCONV_MSG_KEYS = {
    "input": ("gen_ai.input.messages",),
    "output": ("gen_ai.output.messages",),
}


def _calls_from_parts(parts: Any) -> List[Dict[str, Any]]:
    """The tool calls among a GenAI-semconv message's ``parts``, as :func:`_chat_tool_calls` gives them."""
    calls: Dict[int, Dict[str, str]] = {}
    for part in parts if isinstance(parts, (list, tuple)) else ():
        if isinstance(part, dict) and part.get("type") == "tool_call":
            args = part.get("arguments")
            calls[len(calls)] = {
                "id": str(part.get("id") or ""), "function.name": str(part.get("name") or ""),
                "function.arguments": args if isinstance(args, str) else json.dumps(args, default=str) if args else ""}
    return _chat_tool_calls(calls)


def _text_from_parts(parts: Any) -> str:
    """What a GenAI-semconv message says: its text, and a tool result's response.

    Not the tools it calls: ``name(arguments)`` was written here for them, and in a training
    row the model then said that text beside making the call.
    """
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, (list, tuple)):
        return ""
    chunks: List[str] = []
    for part in parts:
        if isinstance(part, str):
            chunks.append(part)
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("reasoning", "thinking", "tool_call"):  # what the model thought or did, not what it said
            continue
        if ptype == "tool_call_response":
            # The semconv field is `response`; Pydantic AI (2.x) writes `result`.
            response = part.get("response", part.get("result", ""))
            chunks.append(response if isinstance(response, str)
                          else json.dumps(response, default=str))
        else:
            content = part.get("content") or part.get("text")
            if content is not None:
                chunks.append(str(content))
    return "\n".join(c for c in chunks if c)


def _system_instructions_text(value: Any) -> Optional[str]:
    """``gen_ai.system_instructions`` as text.

    A plain string (AG2, hand-built spans), or a JSON array of parts (Pydantic AI:
    ``[{"type": "text", "content": "..."}]``), which used to land as that JSON text.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return value or None
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, (list, tuple)):
        return _text_from_parts(value) or None
    return str(value) if value else None


def _semconv_messages(entry: Dict[str, Any], direction: str) -> List[Dict[str, Any]]:
    """One semconv message, with the results of tools in it as a ``tool`` message of their own.

    Pydantic AI sends tool results as a ``user`` message inside its next model
    request, with what the user said next in the same one; the other adapters record
    them as ``tool`` messages, which is what the delivery signals read for a
    ``load_skill`` result.
    """
    parts = entry.get("parts", entry.get("content", ""))
    results: List[Any] = []
    if isinstance(parts, (list, tuple)):
        results = [p for p in parts if isinstance(p, dict) and p.get("type") == "tool_call_response"]
        parts = [p for p in parts if p not in results]
    messages = [{"role": "tool", "content": _text_from_parts(results)}] if results else []
    if parts or not results:
        message = {"role": str(entry.get("role") or _DEFAULT_ROLE[direction]), "content": _text_from_parts(parts)}
        calls = _calls_from_parts(parts)
        messages.append({**message, "tool_calls": calls} if calls else message)
    return messages


def _semconv_messages_from_attrs(
    attrs: Dict[str, Any], direction: str
) -> Optional[List[Dict[str, Any]]]:
    """Rebuild one direction's messages from the GenAI-semconv JSON attribute.

    On input, ``gen_ai.system_instructions`` becomes the leading system message unless a
    system message already carries its text (Pydantic AI keeps its instructions in that
    attribute). It leads even when the messages hold a system message of their own:
    Pydantic AI 2.63 puts a fixed one there on every request to a model with no
    mid-conversation system role (Claude), saying what its ``<system>`` tag means, and
    the first system message is the prompt the trace's manifest takes.
    """
    for key in _SEMCONV_MSG_KEYS[direction]:
        raw = attrs.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError):
                continue
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, (list, tuple)) or not raw:
            continue
        messages: List[Dict[str, Any]] = []
        for entry in raw:
            if isinstance(entry, str):
                messages.append({"role": _DEFAULT_ROLE[direction], "content": entry})
            elif isinstance(entry, dict):
                messages.extend(_semconv_messages(entry, direction))
        if messages and direction == "input":
            system = _system_instructions_text(attrs.get("gen_ai.system_instructions"))
            if system and not any(m["role"].lower() in ("system", "developer")
                                  and m["content"] == system for m in messages):
                messages.insert(0, {"role": "system", "content": system})
        if messages:
            return messages
    return None


def _messages_from_attrs(
    attrs: Dict[str, Any], direction: str
) -> Optional[List[Dict[str, Any]]]:
    """Rebuild one direction's chat messages from span attributes.

    Two wire shapes, both supported. Frameworks that follow OpenInference
    (CrewAI, LlamaIndex/Phoenix, …) split each message across
    ``…{i}.message.role`` and ``…{i}.message.content`` keys; frameworks on
    current GenAI semconv (AG2 among them) put the whole array in one
    ``gen_ai.{input,output}.messages`` JSON attribute. Returns them in order as
    ``{"role", "content"}`` dicts — the shape the other adapters normalize to —
    or None when the span carries neither.

    A message that made tool calls also carries them, as ``tool_calls`` in the
    Chat Completions shape (:func:`_chat_tool_calls`), so a request's earlier
    turns say which tool the model called and with what. Without them a turn
    that only called a tool read as an empty assistant message. Its content
    stays empty, so turn order survives and :func:`_ask_from_rendered_input`
    still tells a tool result from a question.
    """
    found: Dict[int, Dict[str, str]] = {}
    parts: Dict[int, Dict[int, str]] = {}
    call_fields: Dict[int, Dict[int, Dict[str, str]]] = {}
    for key, val in attrs.items():
        # A long conversation's span has thousands of these, and this reads it several times.
        if not key.startswith(_MSG_KEY_STARTS[direction]):
            continue
        part = _MSG_PART_RES[direction].match(key)
        if part:
            parts.setdefault(int(part.group(1)), {})[int(part.group(2))] = str(val)
            continue
        call = _MSG_TOOL_CALL_RES[direction].match(key)
        if call:
            call_fields.setdefault(int(call.group(1)), {}).setdefault(
                int(call.group(2)), {})[call.group(3)] = str(val)
            continue
        for pattern in _MSG_KEY_RES[direction]:
            m = pattern.match(key)
            if m:
                found.setdefault(int(m.group(1)), {})[m.group(2)] = str(val)
                break
    for idx, by_part in parts.items():
        found.setdefault(idx, {}).setdefault(
            "content", "".join(by_part[j] for j in sorted(by_part))
        )
    tool_calls = {idx: calls for idx, by_call in call_fields.items()
                  if (calls := _chat_tool_calls(by_call))}
    for idx in tool_calls:
        found.setdefault(idx, {})
    if not found:
        return _semconv_messages_from_attrs(attrs, direction)
    messages: List[Dict[str, Any]] = []
    for idx in sorted(found):
        fields = found[idx]
        message: Dict[str, Any] = {
            # A message carrying a tool_call_id is a tool's result, whatever role the
            # instrumentor gave it (Anthropic's tool_result travels in a user turn).
            "role": "tool" if fields.get("tool_call_id")
            else (fields.get("role") or ("assistant" if idx in tool_calls
                                         else _DEFAULT_ROLE[direction])),
            "content": fields.get("content", ""),
        }
        if idx in tool_calls:
            message["tool_calls"] = tool_calls[idx]
        messages.append(message)
    return messages


#: The instrumentation scope of the Anthropic SDK's own spans (anthropic >= 1.14).
_ANTHROPIC_SDK_SCOPE = "com.anthropic.sdk"
_OPENINFERENCE_ANTHROPIC_SCOPE = "openinference.instrumentation.anthropic"


def _scope_name(span: Any) -> str:
    return getattr(getattr(span, "instrumentation_scope", None), "name", None) or ""


def _is_anthropic_sdk_non_call(span: Any, operation: str) -> bool:
    """The Anthropic SDK's own span of a request that is no model call (``count_tokens``,
    ``models.list``), and OpenInference's wrapper of a token-count request."""
    return ((operation != "chat" and _scope_name(span).startswith(_ANTHROPIC_SDK_SCOPE))
            or _is_anthropic_token_count(span))


def _is_anthropic_token_count(span: Any) -> bool:
    """Identify the provider's estimation endpoint, never by absent/zero usage.

    OpenInference Anthropic 3.3 wraps ``messages.count_tokens`` as an LLM span with
    a model name and no operation. CrewAI 1.15.33 uses it before real generations.
    That response is a prompt-size estimate, not a generated message or billed usage.
    """
    scope = _scope_name(span)
    return ((scope.startswith(_ANTHROPIC_SDK_SCOPE)
             or scope == "openinference.instrumentation.anthropic")
            and str(getattr(span, "name", "") or "").rsplit(".", 1)[-1] == "count_tokens")


def _is_openai_non_call(span: Any, attrs: Dict[str, Any]) -> bool:
    """A request of the OpenAI client that no model answered, see ``_model_called``."""
    return (_scope_name(span) == "openinference.instrumentation.openai"
            and _model_called(span, attrs) is None)


def _is_anthropic_sdk_call(span: Any) -> bool:
    """The Anthropic SDK's own span of a Messages call (not its Tool Runner's or tools')."""
    return (_scope_name(span).startswith(_ANTHROPIC_SDK_SCOPE)
            and (getattr(span, "attributes", None) or {}).get("gen_ai.operation.name") == "chat")


def _carries_content(attrs: Dict[str, Any]) -> bool:
    """Whether an LLM span carries any of its request's or its response's content."""
    return bool(_rendered_input_from_attrs(attrs) or _output_message_from_attrs(attrs)
                or _preview_from_attrs(attrs, "input") or _preview_from_attrs(attrs, "output"))


def _with_content_from(attrs: Dict[str, Any], wrapper: Dict[str, Any]) -> Dict[str, Any]:
    """A call span's attributes with what only its wrapper span has: the call's own values
    win, and the wrapper's fill in the content (messages, tools) the call left out."""
    merged = dict(wrapper)
    merged.update({k: v for k, v in attrs.items() if v not in (None, "")})
    return merged


# ── Anthropic message threads ─────────────────────────────────
# anthropic >= 2 runs its Tool Runner (and ``client.beta.messages.thread()``) on a
# message thread the API keeps (beta ``message-threads-2026-08-12``). The thread's
# first request is the whole request, with ``thread: {"type": "create"}``. Every later
# one names the reply it follows, ``thread: {"type": "continue", "previous_message_id":
# ...}``, and carries only what is new: a tool result, with no ``system`` and no
# ``tools``. The model answers, and Anthropic bills, the whole conversation, but the
# span holds only the new part, and the API has no way to read a thread back. Recorded
# as sent, every call after a run's first had no prompt and no history.
#
# So each threaded turn's whole input is kept under its reply's id, and a turn that
# continues a reply was sent that reply's turn, the reply, then its own messages. This
# is worked out as the spans reach the exporter, before any trace is assembled. Spans
# arrive in the order they ended, and a reply has ended before the turn after it is
# sent, so the earlier turn is always known first. That holds whichever trace each turn
# is in (a chat's ``thread()`` outlives a run) and however long a run's trace waits for
# its routing decision. A turn whose earlier turns this process never saw (another
# process sent them, or they were evicted) keeps what it was sent, and its span says so.

#: A threaded turn's reply id -> (everything the turn was sent, its reply). Each list
#: shares its messages with the turn before, so a long thread costs a list per turn.
_THREAD_TURNS_MAX = 2048
_thread_turns: "OrderedDict[str, Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]]" = OrderedDict()
_thread_turns_lock = threading.Lock()


def _message_thread(attrs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The ``thread`` field an Anthropic request was sent with, from OpenInference's
    invocation parameters; None for a request with none."""
    raw = attrs.get("llm.invocation_parameters")
    if not isinstance(raw, str) or '"thread"' not in raw:
        return None
    try:
        thread = json.loads(raw).get("thread")
    except (ValueError, TypeError, AttributeError):
        return None
    if isinstance(thread, dict) and thread.get("type") in ("create", "continue"):
        return thread
    return None


def _reply_id(attrs: Dict[str, Any]) -> Optional[str]:
    """The id of the response a call's span recorded: the SDK's span names it, and
    OpenInference's holds the whole response."""
    reply_id = attrs.get("gen_ai.response.id")
    if not reply_id:
        raw = attrs.get("output.value")
        if not isinstance(raw, str) or not raw.startswith("{"):
            return None
        try:
            reply_id = json.loads(raw).get("id")
        except (ValueError, TypeError, AttributeError):
            return None
    return reply_id if isinstance(reply_id, str) and reply_id else None


def _note_thread_turns(spans: Sequence[Any]) -> None:
    """Keep what each threaded Anthropic turn among ``spans`` was sent, whole, under its reply's id."""
    for span in spans:
        attrs = getattr(span, "attributes", None) or {}
        thread = _message_thread(attrs)
        reply_id = _reply_id(attrs) if thread is not None else None
        if thread is None or reply_id is None:
            continue
        sent = _messages_from_attrs(attrs, "input") or []
        if thread["type"] == "continue":
            earlier = _thread_history(thread.get("previous_message_id"))
            if earlier is None:
                continue  # and a turn that follows this one cannot be completed either
            sent = [*earlier, *sent]
        reply = _output_message_from_attrs(attrs)
        with _thread_turns_lock:
            _thread_turns[reply_id] = (sent, reply)
            _thread_turns.move_to_end(reply_id)
            while len(_thread_turns) > _THREAD_TURNS_MAX:
                _thread_turns.popitem(last=False)


def _thread_history(reply_id: Any) -> Optional[List[Dict[str, Any]]]:
    """What a turn that continues ``reply_id`` was sent before its own messages: everything
    that reply's turn was sent, then the reply. None when that turn is not known."""
    if not isinstance(reply_id, str):
        return None
    with _thread_turns_lock:
        turn = _thread_turns.get(reply_id)
        if turn is None:
            return None
        _thread_turns.move_to_end(reply_id)
    sent, reply = turn
    return [*sent, reply] if reply is not None else list(sent)


def _thread_input(attrs: Dict[str, Any]) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """For a call that continues a message thread, everything it was sent and its span's
    record of the thread; ``(None, {})`` for any other call.

    The input is None when this process never saw the turns before the call; the
    record (content-free: a response id and a word) says whether they were restored.
    """
    thread = _message_thread(attrs)
    if thread is None or thread["type"] != "continue":
        return None, {}
    reply_id = _reply_id(attrs)
    with _thread_turns_lock:
        turn = _thread_turns.get(reply_id) if reply_id else None
    record = {"previous_message_id": thread.get("previous_message_id"),
              "earlier_turns": "restored" if turn is not None else "not_seen"}
    # Copies: the kept messages are every later turn's too.
    restored = [dict(message) for message in turn[0]] if turn is not None else None
    return restored, {"decimalai.message_thread": record}


def _rendered_input_from_attrs(
    attrs: Dict[str, Any],
) -> Optional[List[Dict[str, Any]]]:
    """The rendered request for ``LlmCallRecord.rendered_input``.

    Indexed messages when the span carries them; otherwise a single user
    message wrapping whatever prompt content is there (a bare
    ``gen_ai.prompt``/``input.value`` string) — the same fallback the other
    adapters apply to non-message input.
    """
    messages = _messages_from_attrs(attrs, "input")
    if messages:
        return messages
    content = _content_from_attrs(attrs, "input")
    if content is None:
        return None
    return [{"role": "user", "content": content}]


def _ask_from_rendered_input(
    rendered_input: Optional[Sequence[Any]], max_len: int = 200
) -> Optional[str]:
    """The run's ASK — the LAST USER message, not the whole request joined.

    ``user_input_preview`` is a trace-level field meaning "what was asked", and
    the fallback that fills it from an LLM span used to take
    ``_preview_from_attrs(attrs, "input")``: every message joined with newlines
    and cut at ``max_len``. Two things are wrong with that, and only the second
    is about the cap:

    * a rendered chat request LEADS with the system preamble, so once that
      preamble passes the cap the preview is 100% system prompt and 0% user
      question. Measured on CrewAI: a 167-char preamble puts the ask at index
      198 of the join, leaving two of its characters inside a 200-char preview;
    * on turn six of a conversation the join is the entire history, so the
      current ask is drowned in it however large the cap is.

    The rule here is ported verbatim from :func:`decimalai.openai_agents.
    _query_from_input_items`, which already made this exact call for this exact
    field and wrote down why: "The last user message IS the current ask …
    routing on the concatenation would drown the current ask in history." Its
    fallback is ported too — the last message with any text, for a request that
    carries only assistant/tool context and no user turn at all.
    ``decimalai.langchain`` previews ``call.rendered_input[-1]["content"]`` for
    the same field. The OTel exporter was the outlier, not these.

    Returns None when there is nothing to read, so the caller can fall back
    again — to the joined preview, for a span carrying prompt text but no
    messages to choose between.
    """
    entries = [e for e in (rendered_input or []) if isinstance(e, dict)]
    if not entries:
        return None

    def _role(i: int) -> str:
        return str(entries[i].get("role") or "").lower()

    def _text(i: int) -> str:
        c = entries[i].get("content")
        return c if isinstance(c, str) else ""

    fallback: Optional[str] = None
    for i in range(len(entries) - 1, -1, -1):
        content = _text(i)
        if not content.strip():
            continue
        if _role(i) == "user":
            # NOT every role=="user" entry is something a person asked. Anthropic
            # (and anything following its Messages shape) renders a TOOL RESULT
            # as a user turn, so the last user message in a tool loop is machine
            # output — taking it blindly put a tool result in a field that means
            # "what was asked". Measured: it changed user_input_preview on 20
            # anthropic and 19 pydantic-ai traces.
            #
            # The tell is in the turn before it. An assistant message that only
            # made tool calls is kept with EMPTY content precisely so turn order
            # survives (see _messages_from_attrs), so a user turn preceded by a
            # contentless assistant turn is the result coming back — while a
            # genuine follow-up in a chat is preceded by an assistant turn that
            # actually said something. That keeps the ask right in all three
            # shapes: [system, user], the tool loop, and a multi-turn
            # conversation where the LAST user turn really is the current ask.
            if i > 0 and _role(i - 1) == "assistant" and not _text(i - 1).strip():
                continue
            return content[:max_len]
        if fallback is None:
            fallback = content[:max_len]
    return fallback


def _question(attrs: Dict[str, Any], messages: Optional[Sequence[Any]] = None) -> Optional[str]:
    """What a step was asked: the last user message of its request, else whatever input it has.

    An agent's step in Pydantic AI has its conversation under a name of its own. That is all there
    is to read when its model failed: the call's step then holds no messages.
    """
    messages = messages or _messages_from_attrs(attrs, "input") or _messages_from_attrs(
        {"gen_ai.input.messages": attrs.get("pydantic_ai.all_messages")}, "input")
    return _ask_from_rendered_input(messages) or _preview_from_attrs(attrs, "input")


def _answer(attrs: Dict[str, Any]) -> Optional[str]:
    """What a step answered, up to FINAL_OUTPUT_MAX_CHARS. None when it doesn't say."""
    answer = attrs.get("final_result")  # Pydantic AI's agents; a typed answer is its JSON
    result = attrs.get("output.value")
    if isinstance(result, str) and '"raw"' in result:
        crews = _from_json(result)
        if isinstance(crews, dict) and "raw" in crews and "pydantic" in crews:
            answer = crews["raw"]  # CrewAI's result holds this, and every task on the way to it
    if isinstance(answer, str) and answer.strip():
        return answer[:FINAL_OUTPUT_MAX_CHARS]
    if _only_calls_tools(attrs, "output"):
        return None
    return _preview_from_attrs(attrs, "output", FINAL_OUTPUT_MAX_CHARS)


def _output_message_from_attrs(attrs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The response message for ``LlmCallRecord.output``."""
    messages = _messages_from_attrs(attrs, "output")
    if messages:
        # The Responses API returns each function call as an output item of its own,
        # which OpenInference records as a message of its own. The reply is one turn,
        # so it carries every call, as ``LlmCallRecord.tool_calls`` does.
        calls = [call for message in messages for call in message.get("tool_calls", ())]
        if len(messages) == 1 or not calls:
            return messages[0]
        return {**messages[0], "tool_calls": calls}
    content = _content_from_attrs(attrs, "output")
    if content is None:
        return None
    return {"role": "assistant", "content": content}


def _extract_system_prompt(attrs: Dict[str, Any]) -> Optional[str]:
    """Pull the system/developer prompt from an LLM span's attributes.

    Prefers the OpenInference role-indexed input messages; falls back to the
    GenAI-semconv ``gen_ai.system_instructions`` / ``gen_ai.prompt`` keys.
    Returns the RENDERED prompt (callers should capture only the first per
    trace — see _assemble_trace).
    """
    for message in _messages_from_attrs(attrs, "input") or ():
        if message["role"].lower() in ("system", "developer") and message["content"]:
            return message["content"]
    # GenAI-semconv fallback.
    system = _system_instructions_text(attrs.get("gen_ai.system_instructions"))
    if system:
        return system
    val = attrs.get("gen_ai.prompt")
    if val:
        return str(val)
    return None


def _classify_span(name: str, attrs: Dict[str, Any]) -> SpanType:
    """Classify an OTEL span into a DecimalAI SpanType."""
    # Honor an explicit span-kind attribute when a framework supplies one
    # (OpenInference's `openinference.span.kind`, GenAI semconv's
    # `gen_ai.operation.name`) — more reliable than guessing from the name.
    explicit = str(
        attrs.get("openinference.span.kind")
        or attrs.get("gen_ai.operation.name")
        or ""
    ).lower()
    if explicit:
        if "tool" in explicit or "function" in explicit:
            return SpanType.TOOL
        if "agent" in explicit:
            return SpanType.AGENT
        if "retriev" in explicit or "rerank" in explicit:
            return SpanType.RETRIEVAL
        if "chain" in explicit:
            return SpanType.OTHER
        if "llm" in explicit or "chat" in explicit:
            return SpanType.LLM

    name_lower = name.lower()
    if "tool" in name_lower or "function" in name_lower:
        return SpanType.TOOL
    if "agent" in name_lower or "crew" in name_lower:
        return SpanType.AGENT
    if "retriev" in name_lower or "search" in name_lower or "rag" in name_lower:
        return SpanType.RETRIEVAL
    if "chain" in name_lower or "pipeline" in name_lower or "task" in name_lower:
        return SpanType.OTHER
    if "llm" in name_lower or "chat" in name_lower or "generat" in name_lower:
        return SpanType.LLM
    return SpanType.OTHER


def _content_from_attrs(attrs: Dict[str, Any], direction: str) -> Optional[str]:
    """Extract one direction's content from unstructured span attributes."""
    # Patterns are direction-specific: ``gen_ai.prompt`` is an input-side key
    # and ``gen_ai.completion`` output-side, so neither may serve the other
    # direction (an output preview must never surface the prompt).
    if direction == "input":
        key_patterns = (
            "gen_ai.input", "llm.input", "input", "gen_ai.prompt",
            # AG2 tool spans; the key contains neither "input" nor "prompt".
            "gen_ai.tool.call.arguments",
        )
    else:
        key_patterns = (
            "gen_ai.output", "llm.output", "output", "gen_ai.completion",
            "gen_ai.tool.call.result",
        )
    for key_pattern in key_patterns:
        for key, val in attrs.items():
            key_lower = key.lower()
            # Token counts carry the direction as a substring too
            # (gen_ai.usage.input_tokens, llm.usage.completion_tokens) —
            # they are counts, not content, and must never become previews.
            if "token" in key_lower or "usage" in key_lower:
                continue
            # Metadata ABOUT the content is not the content. The scan matches
            # key names by substring, so `input.mime_type` matches the "input"
            # pattern — and once blank attributes are skipped, a span carrying
            # `input.value=""` alongside `input.mime_type="application/json"`
            # falls through to the mime type and reports it as the prompt.
            # A preview reading "application/json" is indistinguishable
            # downstream from a model that was really shown that string.
            if key_lower.endswith(_NON_CONTENT_KEY_SUFFIXES):
                continue
            if _INDEXED_MSG_NAMESPACE_RE.match(key_lower):
                continue
            if key_pattern in key_lower:
                text = str(val)
                # A blank attribute is not content, and must not be reported as
                # if it were. CrewAI's kickoff span carries ``crew_inputs=''``
                # whenever the crew was started without an inputs dict — the
                # common shape — and that key matches the "input" pattern. A
                # bare `return str(val)` therefore answered "" for a span that
                # simply carries no input, which is a DIFFERENT claim from
                # "there is none": the empty string is a value, so
                # _assemble_trace's `if root_input is not None` accepted it,
                # set the trace preview to "" and suppressed the LLM fallback
                # that had the real prompt. Keep scanning instead — a later key
                # (or a later pattern) may hold the actual content.
                if not text.strip():
                    continue
                return text
    return None


def _only_calls_tools(attrs: Dict[str, Any], direction: str) -> List[Dict[str, str]]:
    """The calls of semconv messages that say nothing beside them, each ``{"name", "arguments"}``."""
    if not any(attrs.get(key) for key in _SEMCONV_MSG_KEYS[direction]):
        return []
    messages = _messages_from_attrs(attrs, direction) or []
    if any(message["content"] for message in messages):
        return []
    return [call["function"] for message in messages for call in message.get("tool_calls", ())]


def _preview_from_attrs(
    attrs: Dict[str, Any], direction: str, max_len: int = 200
) -> Optional[str]:
    """Extract a preview string from span attributes."""
    messages = _messages_from_attrs(attrs, direction)
    if messages:
        joined = "\n".join(m["content"] for m in messages if m["content"])
        if joined:
            return joined[:max_len]
        if calls := _only_calls_tools(attrs, direction):
            return "\n".join(f"{call['name']}({call['arguments']})" for call in calls)[:max_len]
    content = _content_from_attrs(attrs, direction)
    return content[:max_len] if content is not None else None


def _infer_provider(model: Optional[str]) -> Optional[str]:
    """Infer provider from model name."""
    if not model:
        return None
    m = model.lower()
    if "gpt" in m or "o1" in m or "o3" in m or "davinci" in m:
        return "openai"
    if "claude" in m:
        return "anthropic"
    if "gemini" in m:
        return "google"
    if "mistral" in m or "mixtral" in m:
        return "mistral"
    if "llama" in m:
        return "meta"
    if "command" in m or "coral" in m:
        return "cohere"
    return None
