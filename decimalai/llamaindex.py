"""LlamaIndex integration for DecimalAI.

Provides a ``DecimalSpanHandler`` that plugs into LlamaIndex's
instrumentation dispatcher (llama-index-core>=0.14.25) to capture query engine,
retriever, LLM, and embedding spans as DecimalAI traces.

Usage::

    import decimalai
    decimalai.init(api_key="...")

    from decimalai.llamaindex import instrument
    instrument(agent_name="my-rag-agent")

    # Then use LlamaIndex as normal — traces are auto-captured
    from llama_index.core import VectorStoreIndex
    index = VectorStoreIndex.from_documents(documents)
    response = index.as_query_engine().query("What is the revenue?")

Serving more than one agent from one process — ``instrument()`` installs ONE
handler on LlamaIndex's root dispatcher and installing again double-traces, so
name the RUN rather than re-installing::

    from decimalai.providers import agent_run

    with agent_run("billing-rag"):
        response = billing_engine.query("Why was I charged twice?")

The name is read when the run's first span opens, off the caller's own context,
so threads and asyncio tasks each keep their own — as does each run's manifest.

Alternative — if you prefer the OTEL path (requires more packages)::

    pip install openinference-instrumentation-llama-index
    decimalai.init(api_key="...", otel=True)
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
    LlamaIndexInstrumentor().instrument()

Requires: ``pip install "decimalai[llamaindex]"``
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import sys
import weakref
from collections.abc import Mapping
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from ._provider_run import _enclosing_trace_id
from ._usage import anthropic_cache_split
from .schema.trace import (
    FINAL_OUTPUT_MAX_CHARS,
    RunTrace,
    ToolCallRecord,
    chat_tool_call,
)

logger = logging.getLogger("decimalai.llamaindex")

# Core 0.14.25 starts synthesis lazily while the caller consumes the response.
# Scope that work to its retained query tree only during each iterator step;
# no process-global fallback may attach another concurrent request to it.
_stream_parent: ContextVar[Optional[Tuple[Any, str]]] = ContextVar("decimal_llama_stream_parent", default=None)

# Span types that mean "this tree did agent work". A tree containing none of
# them is index-time plumbing, not a run — see ``_is_setup_tree``.
_RUN_SPAN_TYPES = frozenset({"query", "retrieve", "synthesize", "llm"})


# ── LlamaIndex span handler ──────────────────────────────────────


class DecimalSpanHandler:
    """LlamaIndex SpanHandler that converts spans into DecimalAI traces.

    Buffers spans by their root span ID, then assembles and sends a
    complete RunTrace when the root span exits.

    Integrates with LlamaIndex's instrumentation dispatcher, which drives
    handlers exclusively through ``span_enter()`` / ``span_exit()`` /
    ``span_drop()``. Those delegate to the buffering logic:
    - ``new_span()`` → start buffering
    - ``prepare_to_exit_span()`` → if root, flush → RunTrace
    - ``prepare_to_drop_span()`` → clean up on error
    """

    def __init__(self, agent_name: Optional[str] = None):
        import threading

        from .schema.manifest import ManifestTracker

        # The name to file a run under when nothing named it — see
        # `_resolve_agent_name`. NOT the answer for every run: `instrument()`
        # publishes ONE handler process-wide, so treating this as the answer
        # filed every agent's traffic under whoever installed first.
        self.agent_name = agent_name or "llamaindex-agent"
        #: `instrument(on_trace=...)`: given a copy of each finished trace.
        self.on_trace: Optional[Callable[[RunTrace], None]] = None
        # span_id → span data dict
        self._spans: Dict[str, Dict[str, Any]] = {}
        # root_span_id → list of child span_ids (including root)
        self._trees: Dict[str, List[str]] = {}
        # span_id → parent_span_id
        self._parents: Dict[str, Optional[str]] = {}
        # root_span_id → the agent this tree belongs to, resolved when the
        # tree OPENED. Read at flush time, never re-resolved there: three of
        # the four flush paths run outside the caller's context (the stream
        # tee, `close()` at dispatcher shutdown, and the dispatcher's own
        # asyncio done-callback, which runs in a COPIED context), so a
        # flush-time read is right by luck on the sync path and wrong on the
        # rest. Popped by `_cleanup_tree` alongside `_trees`.
        self._tree_agents: Dict[str, str] = {}
        # root_span_id → the `decimalai.start_trace()` the tree opened inside, for the same reason.
        self._tree_parents: Dict[str, Optional[str]] = {}
        # Manifest auto-detection state: version the model config
        # so manifest diff / compat gating engages for LlamaIndex (RAG) agents.
        #
        # Every slot below is keyed by AGENT NAME — the same shape
        # `decimalai/adk.py` and `decimalai/langchain.py` already use. They
        # used to be single slots, which is survivable only in a one-agent
        # process: the manifest hash does not include the agent name (see
        # `schema.manifest._compute_overall_hash`), so a second agent with the
        # same structure deduped against the first, never registered, and had
        # the first agent's manifest_id stamped on its traces.
        self._manifest_trackers: Dict[str, ManifestTracker] = {}
        self._manifest_ids: Dict[str, str] = {}
        self._manifest_id: Optional[str] = None  # last registration, any agent
        self._manifest_lock = threading.RLock()
        # agent → the model config seen on ANY of its trees so far. Sticky:
        # index construction and bare retrieval have no model, and letting the
        # manifest drop back to model-less between two query trees would churn
        # the manifest version on every such tree without any real config
        # change. Per-agent, or agent B inherits agent A's model and declares
        # a config it never ran.
        self._seen_models: Dict[str, Dict[str, Any]] = {}
        # Agents holding a manifest_id the backend acknowledged (registered or
        # adopted). Distinct from `_manifest_ids`, which also holds the
        # client-side id from a FAILED registration — that case must keep
        # retrying.
        self._manifest_confirmed: set[str] = set()
        # Agents already asked the platform "do you have a manifest for me?"
        # on the nothing-to-declare path. One probe per agent per process.
        self._adoption_probed: set[str] = set()
        # Roots whose flush is waiting on a streamed response to be delivered.
        self._deferred_roots: set[str] = set()
        # The subset of those that are a bare LLM stream (``llm.stream_chat()``
        # with nothing around it), each with the finalizer that ships it if the
        # caller drops the generator before its end event. See
        # ``_defer_for_llm_stream``.
        self._llm_stream_roots: Dict[str, weakref.finalize] = {}

    def class_name(self) -> str:
        """Return the class name for LlamaIndex's handler registry."""
        return "DecimalSpanHandler"

    # ── Run identity ─────────────────────────────────────────────

    def _resolve_agent_name(self, tags: Optional[Dict[str, Any]] = None) -> str:
        """Whose run is starting HERE — asked once, when the tree opens.

        ``instrument()`` installs one handler on LlamaIndex's ROOT dispatcher
        and the dispatcher never gives it back, so the install-time name cannot
        be the answer for a process that serves more than one agent: every run
        after the first was filed under the first agent's name, and eight
        concurrent lanes arrived as one agent's history. Re-installing is not
        an escape hatch either — handlers are additive, so a second install
        makes one query post two traces.

        Two per-run channels are consulted, both of which are read on the
        CALLER's context at span-enter, so both survive threads and asyncio
        tasks (context propagates parent → child, the only direction used):

        1. LlamaIndex's own ``instrument_tags({"agent_name": ...})``, which the
           dispatcher snapshots and hands to ``span_enter(tags=...)``;
        2. :func:`decimalai.providers.agent_run`, the SDK-wide run scope — the
           same ContextVar the raw-provider and Pydantic AI rails read.

        Falling back, in order, to ``instrument(agent_name=...)`` and the
        default. A process that names nothing keeps exactly its old behaviour.
        """
        if isinstance(tags, dict):
            for key in ("agent_name", "decimal_agent_name"):
                tagged = tags.get(key)
                if isinstance(tagged, str) and tagged.strip():
                    return tagged
        try:
            from .otel import _active_agent_name

            scoped = _active_agent_name.get()
        except Exception:  # pragma: no cover - otel is a core dep
            scoped = None
        if isinstance(scoped, str) and scoped.strip():
            return scoped
        return self.agent_name

    def _agent_for(self, root_id: str) -> str:
        """The agent a buffered tree belongs to, or the install-time default."""
        return self._tree_agents.get(root_id) or self.agent_name

    # ── Dispatcher-facing interface ──────────────────────────────
    #
    # The dispatcher never calls new_span/prepare_to_* directly — it only
    # invokes span_enter/span_exit/span_drop, and it wraps each call in
    # ``except BaseException: pass``, so a missing method is swallowed
    # silently. Without these three delegates the handler receives nothing.

    def span_enter(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        parent_id: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Dispatcher notice that a span started — delegates to ``new_span``."""
        self.new_span(
            id_=id_, bound_args=bound_args, instance=instance,
            parent_span_id=parent_id, tags=tags,
        )

    def span_exit(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        result: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Dispatcher notice that a span completed — delegates to
        ``prepare_to_exit_span``."""
        self.prepare_to_exit_span(
            id_=id_, bound_args=bound_args, instance=instance, result=result,
        )

    def span_drop(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        err: Optional[BaseException] = None,
        **kwargs: Any,
    ) -> None:
        """Dispatcher notice that a span errored — delegates to
        ``prepare_to_drop_span``."""
        self.prepare_to_drop_span(
            id_=id_, bound_args=bound_args, instance=instance, err=err,
        )

    @property
    def open_spans(self) -> Dict[str, Dict[str, Any]]:
        """Spans buffered but not yet flushed, keyed by span id.

        ``Dispatcher.shutdown()`` iterates ``handler.open_spans`` with no
        exception guard (then span-drops each and calls ``close()``), so
        the attribute is part of the handler contract.
        """
        return self._spans

    def capture_propagation_context(self) -> Dict[str, Any]:
        """What another process would need to go on with this trace: nothing here does.

        The dispatcher asks every handler each time a workflow starts, which every agent of
        LlamaIndex is, and warns with a traceback about one that has no such method.
        """
        return {}

    def restore_propagation_context(self, context: Dict[str, Any]) -> None:
        """The other half of :meth:`capture_propagation_context`."""

    def close(self) -> None:
        """Dispatcher shutdown hook — ship any tree still awaiting a stream.

        Trees normally flush as their roots exit; a tree whose root returned a
        live stream flushes from the pass-through wrapper or the LLM's end event
        instead (see ``_defer_for_stream``). If the process is shutting down
        with a stream still undelivered, ship what we have rather than lose the
        trace.
        """
        for root_id in list(self._deferred_roots):
            self._deferred_roots.discard(root_id)
            try:
                self._flush_tree(root_id)
            except Exception:  # pragma: no cover - shutdown is best-effort
                logger.debug("Failed to flush deferred tree %s on close", root_id,
                             exc_info=True)

    def new_span(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        parent_span_id: Optional[str] = None,
        tags: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Optional[str]:
        """Called when a new span starts.

        Args:
            id_: The span ID assigned by LlamaIndex.
            bound_args: The bound arguments to the function being traced.
            instance: The object instance (e.g., QueryEngine, LLM).
            parent_span_id: Parent span ID, or None if this is root.
            tags: Optional tags.

        Returns:
            The span ID (passthrough).
        """
        if parent_span_id is None:
            owner = _stream_parent.get()
            if owner and owner[0] is self and owner[1] in self._spans:
                parent_span_id = owner[1]
            else:
                parent_span_id = self._llm_stream_running_here()

        name = _get_span_name(instance, bound_args, span_id=id_)
        span_type = _classify_span(instance)
        if span_type == "llm" and name.rpartition(".")[2].startswith("_"):
            # `_prepare_chat_with_tools` only puts the request together; the call is the
            # step after it. Taken for a call, it doubled an agent's calls to its model.
            span_type = _PREPARES_A_CALL

        span_data: Dict[str, Any] = {
            "id": id_,
            "parent_span_id": parent_span_id,
            "started_at": datetime.now(timezone.utc),
            "ended_at": None,
            # Classify the span type from the instance
            "span_type": span_type,
            "name": name,
            "status": "running",
            "input_preview": _given(bound_args),
            "output_preview": None,
            # The whole answer, where this step is the top of its tree.
            "answer": None,
            # LLM-specific fields
            "model_name": None,
            "provider": None,
            "input_tokens": None,
            "output_tokens": None,
            # Prompt-cache counts, each provider's own convention — see
            # LlmCallRecord.cache_read_tokens. None = not reported.
            "cache_read_tokens": None,
            "cache_creation_tokens": None,
            "temperature": None,
            "tool_name": _tool_name(instance) if span_type == "tool" else None,
            # (the model's id for the call, what the tool said, whether it failed), on an agent's `call_tool`.
            "came_of_it": None,
            "is_llm_call": False,
            # The exact request/response text, for LlmCallRecord. Distinct from
            # the previews above: a preview is truncated for a human, these two
            # are what an SFT/replay consumer reads back as the turn itself.
            "rendered_input": None,
            "output_text": None,
            "tool_calls": None,
        }

        # Extract LLM metadata only for true chat/completion spans. Key off the
        # already-computed span_type so embeddings (OpenAIEmbedding, etc.) — which
        # _classify_span resolves to "embed" — are NOT treated as LLM calls. A
        # broader name heuristic here would misroute them into LlmCallRecord and
        # hunt for completion_tokens they never emit.
        if instance is not None and span_data["span_type"] == "llm":
            span_data["is_llm_call"] = True
            span_data["model_name"] = getattr(instance, "model", None) or getattr(instance, "model_name", None)
            if span_data["model_name"] is None:
                # Not every wrapper has a .model attr (MockLLM, some vendors),
                # but every LlamaIndex LLM exposes LLMMetadata.model_name.
                # metadata is a computed property, so guard it.
                try:
                    span_data["model_name"] = instance.metadata.model_name
                except Exception:
                    pass
            span_data["temperature"] = getattr(instance, "temperature", None)
            span_data["provider"] = _detect_provider(instance)
            # The traced call's own arguments are the ONLY place the fully
            # rendered prompt exists: LlamaIndex assembles template + retrieved
            # context + query into one string on the way in, and that string is
            # nowhere on the response. Without it every LlamaIndex trace shipped
            # with rendered_input=null — the run was recorded, the prompt was
            # not, and nothing downstream could replay or grade the turn.
            span_data["rendered_input"] = _rendered_input_from_bound_args(bound_args)
            asked = _last_question(span_data["rendered_input"])
            if asked:
                span_data["input_preview"] = _truncate(asked)

        self._spans[id_] = span_data
        self._parents[id_] = parent_span_id

        # Track tree
        root_id = self._find_root(id_)
        self._trees.setdefault(root_id, []).append(id_)
        # Whose run is this? Answered once, on the first span of the tree,
        # while we are still on the caller's thread/task. Guarded on its own:
        # the dispatcher wraps every handler call in `except BaseException:
        # pass`, so anything that raises here would silently drop the ENTIRE
        # trace with no log line at all.
        if root_id not in self._tree_agents:
            self._tree_parents[root_id] = _enclosing_trace_id()
            try:
                self._tree_agents[root_id] = self._resolve_agent_name(tags)
            except Exception:  # pragma: no cover - defensive
                logger.debug("Could not resolve the agent for tree %s", root_id,
                             exc_info=True)
                self._tree_agents[root_id] = self.agent_name

        return id_

    def prepare_to_exit_span(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        result: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Called when a span completes successfully.

        If this is the root span of a tree, assembles and sends the
        full RunTrace to the DecimalAI backend.

        Args:
            id_: The span ID.
            bound_args: The bound arguments.
            instance: The object instance.
            result: The return value of the traced function.
        """
        span_data = self._spans.get(id_)
        if not span_data:
            return

        span_data["ended_at"] = datetime.now(timezone.utc)
        span_data["status"] = "success"
        span_data["output_preview"] = _safe_preview(result)
        if span_data["tool_name"] and getattr(result, "is_error", None) is True:
            span_data["status"] = "error"  # a ToolOutput that says so: nothing was raised
        call_id, said = getattr(result, "tool_id", None), getattr(result, "tool_output", None)
        if said is not None and isinstance(call_id, str) and isinstance(getattr(said, "is_error", None), bool):
            span_data["came_of_it"] = (call_id, str(said.content)[:_TOOL_RESULT_MAX_CHARS], said.is_error)

        # Extract LLM response metadata
        if span_data["is_llm_call"] and result is not None:
            self._extract_llm_result(span_data, result)

        # If this is the root span, flush the entire tree
        parent = self._parents.get(id_)
        if parent is None or parent not in self._spans:
            if self._defer_for_stream(id_, span_data, result):
                return
            span_data["answer"] = (
                span_data["output_text"] or _safe_preview(result, FINAL_OUTPUT_MAX_CHARS)
            )
            self._flush_tree(id_)

    def prepare_to_drop_span(
        self,
        id_: str,
        bound_args: Any,
        instance: Optional[Any] = None,
        err: Optional[Exception] = None,
        **kwargs: Any,
    ) -> None:
        """Called when a span is dropped (error occurred).

        Args:
            id_: The span ID.
            bound_args: The bound arguments.
            instance: The object instance.
            err: The exception that caused the drop.
        """
        span_data = self._spans.get(id_)
        if not span_data:
            return

        # Only a span that is still RUNNING becomes an error. `shutdown()`
        # span-drops everything the handler is holding, which includes the
        # completed spans of a tree that is merely waiting on its stream —
        # re-stamping those would turn a successful run into a failed one.
        if span_data.get("status") == "running":
            span_data["ended_at"] = datetime.now(timezone.utc)
            span_data["status"] = "error"
            span_data["output_preview"] = str(err)[:500] if err else None

        # If root, flush anyway (we want to capture failed traces too)
        parent = self._parents.get(id_)
        if parent is None or parent not in self._spans:
            # Ship it now; a stream still in flight no longer owns the flush.
            self._deferred_roots.discard(id_)
            self._flush_tree(id_)

    # ── Streamed responses ───────────────────────────────────────

    def record_llm_result(self, span_id: Optional[str], response: Any) -> None:
        """Stamp an LLM response onto its span, from the dispatcher's own event.

        LlamaIndex fires ``LLMChatEndEvent`` / ``LLMCompletionEndEvent``
        carrying the ``span_id`` the call belongs to. For a STREAMED call this
        is the only place the finished response appears at all: the traced
        function returned a generator, so ``prepare_to_exit_span`` saw no
        usage, and the event does not fire until the caller has consumed the
        stream. Fills only fields the span is still missing.

        In a tree held open for a bare LLM stream, this event is what ships it.
        """
        if not span_id or response is None:
            return
        span_data = self._spans.get(span_id)
        if not span_data or not span_data.get("is_llm_call"):
            return
        try:
            self._extract_llm_result(span_data, response)
            if span_data.get("ended_at") is not None:
                # The span already exited — it handed back a generator, so the
                # call really ran until now, not until the generator existed.
                # (Non-streamed calls fire this event BEFORE span_exit, so
                # ended_at is still None there and nothing is overwritten.)
                span_data["ended_at"] = datetime.now(timezone.utc)
        except Exception:  # pragma: no cover - never break the caller's run
            logger.debug("Failed to record LLM result for span %s", span_id, exc_info=True)
        self._end_llm_stream_of(span_id)

    def record_llm_exception(self, span_id: Optional[str], exception: Any) -> None:
        """A streamed LLM call raised while the caller was reading it.

        LlamaIndex reports that as an ``ExceptionEvent`` carrying the span id,
        and fires no end event after it. Only a tree held open for a bare LLM
        stream acts on it: the call is marked failed and the trace ships.
        ``GeneratorExit`` is the caller closing the stream early (or dropping
        it), which is not a failure of the call.
        """
        if not span_id or span_id not in self._spans:
            return
        if self._find_root(span_id) not in self._llm_stream_roots:
            return
        if exception is not None and not isinstance(exception, GeneratorExit):
            span_data = self._spans[span_id]
            span_data["status"] = "error"
            span_data["output_preview"] = (str(exception) or type(exception).__name__)[:500]
        self._end_llm_stream_of(span_id)

    def _end_llm_stream_of(self, span_id: str) -> None:
        """Ship the bare-stream tree ``span_id`` belongs to, if it is one.

        The FIRST end event in such a tree finishes it. Wrapped calls end
        inside-out — ``stream_complete`` wrapping ``stream_chat`` fires the inner
        call's event, which carries the usage, then its own with the same
        response — and ``LLM.stream()`` never fires one of its own at all, so
        waiting for the root's event would hold some trees until the caller
        dropped the generator.
        """
        root_id = self._find_root(span_id)
        if root_id in self._llm_stream_roots:
            self._finish_llm_stream(root_id)

    def _defer_for_stream(self, root_id: str, root_data: Dict[str, Any], result: Any) -> bool:
        """Hold a tree open until its streamed response has been delivered.

        ``query_engine.query(..., streaming=True)`` returns while the answer is
        still arriving, so flushing at root exit ships a trace with no output
        and no token counts — the LLM's own end event has not fired yet.

        Swap a PASS-THROUGH wrapper into the response's generator: the app
        receives every token unchanged and in order, while the wrapper
        accumulates the preview and flushes when the stream ends — exhausted,
        errored, or abandoned (see :class:`_StreamTee`), so no trace is held
        hostage by a caller who walks away.

        Returns True when the flush was deferred.
        """
        from . import _config

        if not _config._is_enabled():
            return False  # tracing off — do not touch the app's objects at all

        gen = _live_stream_gen(result)
        if gen is None:
            return self._defer_for_llm_stream(root_id, root_data, result)

        def _done(chunks: List[str]) -> None:
            self._finish_stream(root_id, root_data, chunks)

        tee_cls = _AsyncStreamTee if inspect.isasyncgen(gen) else _StreamTee
        try:
            result.response_gen = tee_cls(gen, _done, parent=(self, root_id))
        except Exception:  # pragma: no cover - read-only/exotic response object
            logger.debug("Could not wrap streamed response; flushing now", exc_info=True)
            return False
        self._deferred_roots.add(root_id)
        return True

    def _defer_for_llm_stream(
        self, root_id: str, root_data: Dict[str, Any], result: Any
    ) -> bool:
        """Hold a bare LLM stream's tree until LlamaIndex's end event for it.

        ``llm.stream_chat()`` / ``stream_complete()`` with nothing around them
        make the LLM span the root, and it exits when the generator is handed
        back — before a single token, so before any usage exists. The counts
        arrive on ``LLMChatEndEvent`` / ``LLMCompletionEndEvent`` once the caller
        has read the stream (``record_llm_result``), and that event ships the
        tree.

        The generator is the caller's own object and is left exactly as it is
        (there is no response wrapper to swap a pass-through into, unlike the
        query-engine case). The bound is a finalizer on it instead: a stream the
        caller drops unread, or stops reading, is collected, and the tree ships
        then with what it has — the same bound ``_StreamTee.__del__`` gives.

        Returns True when the flush was deferred.
        """
        if not root_data.get("is_llm_call"):
            return False
        if not (inspect.isgenerator(result) or inspect.isasyncgen(result)):
            return False
        try:
            finalizer = weakref.finalize(result, self._finish_llm_stream, root_id)
        except TypeError:  # pragma: no cover - generators take weak references
            return False
        self._llm_stream_roots[root_id] = finalizer
        self._deferred_roots.add(root_id)
        return True

    def _llm_stream_running_here(self) -> Optional[str]:
        """The held bare-stream tree whose generator is executing on THIS call stack.

        A span that opens while the caller is reading a held stream, with no
        parent of its own, is work that stream started lazily. CustomLLM's
        default ``astream_chat`` (MockLLM's too) calls the sync ``stream_chat``
        from inside the async generator, outside every span, so it would land
        as a second tree carrying the same call's counts — one call billed
        twice. Like ``_stream_parent`` for a query engine's stream, it belongs
        to the tree being read.

        "Being read" is checked on this thread's own stack (the generator's
        frame among the callers), not just the generator's running flag: on a
        server another thread may be reading ITS stream at this moment.
        """
        if not self._llm_stream_roots:
            return None
        running: List[Tuple[Any, str]] = []
        for root_id, finalizer in list(self._llm_stream_roots.items()):
            held = finalizer.peek()
            if held is None:
                continue
            gen = held[0]
            if getattr(gen, "gi_running", False) or getattr(gen, "ag_running", False):
                frame = getattr(gen, "gi_frame", None) or getattr(gen, "ag_frame", None)
                if frame is not None and root_id in self._spans:
                    running.append((frame, root_id))
        if not running:
            return None
        caller = sys._getframe(1)
        while caller is not None:
            for frame, root_id in running:
                if caller is frame:
                    return root_id
            caller = caller.f_back
        return None

    def _finish_llm_stream(self, root_id: str) -> None:
        """Ship a bare LLM stream's tree (exactly once).

        Reached from the end event, an ``ExceptionEvent``, or the generator's
        finalizer — which can run on whichever thread collects it, so the
        exactly-once gate is a single atomic ``set.remove``.
        """
        try:
            self._deferred_roots.remove(root_id)
        except KeyError:
            return  # already shipped
        finalizer = self._llm_stream_roots.pop(root_id, None)
        if finalizer is not None:
            finalizer.detach()
        try:
            root_data = self._spans.get(root_id)
            if root_data is not None:
                root_data["ended_at"] = datetime.now(timezone.utc)
                if root_data.get("output_preview") is None:
                    text = next((self._spans[sid].get("output_text")
                                 for sid in self._trees.get(root_id, [])
                                 if sid in self._spans and self._spans[sid].get("output_text")),
                                None)
                    if text:
                        root_data["output_preview"] = _truncate(text)
                        root_data["answer"] = text
            self._flush_tree(root_id)
        except Exception:  # pragma: no cover - may run during interpreter GC
            logger.debug("Failed to flush streamed LLM tree %s", root_id, exc_info=True)

    def _finish_stream(
        self, root_id: str, root_data: Dict[str, Any], chunks: List[str]
    ) -> None:
        """Close out a streamed root and flush its tree (exactly once)."""
        if root_id not in self._deferred_roots:
            return  # already flushed by close(), or already finished
        self._deferred_roots.discard(root_id)
        try:
            # The run really ended when the last token landed, not when the
            # generator was handed over — latency should say so.
            root_data["ended_at"] = datetime.now(timezone.utc)
            if chunks:
                root_data["answer"] = "".join(chunks)
                root_data["output_preview"] = _truncate(root_data["answer"])
            self._flush_tree(root_id)
        except Exception:  # pragma: no cover - may run during interpreter GC
            logger.debug("Failed to flush streamed tree %s", root_id, exc_info=True)

    # ── Internal helpers ─────────────────────────────────────────

    def _find_root(self, span_id: str) -> str:
        """Walk up the parent chain to find the root span ID."""
        current = span_id
        visited = set()
        while current in self._parents and self._parents[current] is not None:
            if current in visited:
                break
            visited.add(current)
            current = self._parents[current]
        return current

    def _ancestors(self, span_id: str) -> List[str]:
        """Parent chain of ``span_id``, nearest first.

        Bounded by a visited set — a malformed parent link that cycles would
        otherwise spin the caller's thread inside the dispatcher.
        """
        chain: List[str] = []
        current = self._parents.get(span_id)
        seen = {span_id}
        while current is not None and current not in seen:
            seen.add(current)
            chain.append(current)
            current = self._parents.get(current)
        return chain

    def _outermost_ancestor_in(self, span_id: str, ids: set[str]) -> str:
        """Highest ancestor of ``span_id`` that is in ``ids``, else ``span_id``."""
        outermost = span_id
        for ancestor in self._ancestors(span_id):
            if ancestor in ids:
                outermost = ancestor
        return outermost

    def _nearest_ancestor_span(
        self, span_id: str, span_uuids: Dict[str, UUID]
    ) -> Optional[UUID]:
        """TraceSpan id of the nearest ancestor that was emitted as a span."""
        for ancestor in self._ancestors(span_id):
            if ancestor in span_uuids:
                return span_uuids[ancestor]
        return None

    def _extract_llm_result(self, span_data: Dict[str, Any], result: Any) -> None:
        """Extract token counts and model info from an LLM response.

        Every source is tried and each field is filled only if still missing,
        rather than the first matching source winning outright. Two reasons:
        a provider can put the model on ``raw`` and the counts in
        ``additional_kwargs`` (OpenAI does both), and the same span is offered
        a response twice — once from the LLM end event, once from the traced
        function's return value — so whichever arrives second must not
        overwrite real numbers with ``None``.

        A response and the usage inside it are each a dict or an object, and
        not necessarily the same kind: llama-index-llms-anthropic hands over
        ``raw=dict(message)``, a dict whose ``"usage"`` is still an
        ``anthropic.types.Usage`` object. So every level is read with
        :func:`_field`, which takes either.

        Never raises. When the LLM call is the root of its tree (a bare
        ``llm.chat()``), an exception here would skip the flush that follows
        in ``prepare_to_exit_span``, losing the whole trace rather than the
        counts.
        """
        if result is None:
            return
        try:
            _read_llm_result(span_data, result)
        except Exception:
            logger.debug("Could not read the LLM response's usage", exc_info=True)

    def _flush_tree(self, root_id: str) -> None:
        """Assemble spans into a RunTrace and send to the backend.

        The buffers are released in a ``finally`` so a tree that dies on the
        way to the wire — a payload the schema rejects, a sender that raises —
        still stops occupying memory. These adapters run inside long-lived web
        servers, where "the run ended by raising" is a leak of a whole span
        tree per request, not a one-off.
        """
        try:
            self._build_and_send(root_id)
        finally:
            self._cleanup_tree(root_id)

    def _build_and_send(self, root_id: str) -> None:
        """Assemble one buffered tree into a RunTrace and hand it to the sender."""
        from . import _config
        from .schema.common import SpanType, Status, source_of_a_run
        from .schema.trace import LlmCallRecord, TraceSpan

        if not _config._is_enabled():
            return

        try:
            client = _config._get_client()
        except Exception:
            logger.debug("SDK not initialized, skipping LlamaIndex trace flush")
            return

        span_ids = self._trees.get(root_id, [root_id])
        spans_data = [self._spans[sid] for sid in span_ids if sid in self._spans]

        if not spans_data:
            return

        if _is_setup_tree(spans_data):
            logger.debug(
                "Skipping LlamaIndex setup tree %s (%d spans, no query/retrieval/model)",
                root_id, len(spans_data),
            )
            return

        # A span the backend can store has to have ended. `dispatcher.shutdown()`
        # drops the ROOT first (open_spans is insertion-ordered), which flushes
        # the tree while its children are still running — every one of them
        # carries ended_at=None and ingest rejects the WHOLE trace with
        # "spans[i]: 'ended_at' is required". Close them out here: they did end,
        # abnormally, at flush time.
        now = datetime.now(timezone.utc)
        for sd in spans_data:
            if sd.get("ended_at") is None:
                sd["ended_at"] = now
                if sd.get("status") == "running":
                    sd["status"] = "error"
                    sd["output_preview"] = sd.get("output_preview") or (
                        "span never completed (process shut down mid-run)"
                    )

        root_data = self._spans.get(root_id, {})
        spans_data = [sd for sd in spans_data if sd.get("span_type") != _PREPARES_A_CALL]
        # What a tool did, and an agent it asked. Not a tool that is itself the whole run.
        for_a_tool = {
            sd["id"] for sd in spans_data
            if any(self._spans[sid].get("span_type") == "tool"
                   for sid in [sd["id"], *self._ancestors(sd["id"])][:-1] if sid in self._spans)
        }

        llm_ids = {sd["id"] for sd in spans_data if sd.get("is_llm_call")}
        # Mint every TraceSpan id up front: a child has to reference its
        # parent's id, and the dispatcher hands spans over in enter order, not
        # parent-resolved order. LLM spans become LlmCallRecords instead, so
        # they get no TraceSpan id and a child of one re-parents to the nearest
        # ancestor that does (never a dangling reference).
        span_uuids: Dict[str, UUID] = {
            sd["id"]: uuid4() for sd in spans_data if sd["id"] not in llm_ids
        }

        # LlamaIndex instruments both the public wrapper (``OpenAI.predict``)
        # and the inner call it delegates to (``OpenAI.chat``), so ONE real
        # request enters the tree as two spans — and only the inner one sees
        # the raw response, hence the token counts. Group each nested LLM span
        # with its outermost LLM ancestor and emit one record per group.
        llm_groups: Dict[str, List[Dict[str, Any]]] = {}
        for sd in spans_data:
            if sd.get("is_llm_call"):
                outer_id = self._outermost_ancestor_in(sd["id"], llm_ids)
                group = llm_groups.setdefault(outer_id, [])
                # Wrapper first — _merge_llm_spans fills each field from the
                # first member that has it, starting at group[0].
                if sd["id"] == outer_id:
                    group.insert(0, sd)
                else:
                    group.append(sd)

        def asked(call_id: str, name: str, args: Dict[str, Any]) -> ToolCallRecord:
            said, failed = came_of.get(call_id, (None, False))
            return ToolCallRecord(tool_name=name, args=args, result=said,
                                  status=Status.ERROR if failed else Status.SUCCESS)

        came_of = {sd["came_of_it"][0]: sd["came_of_it"][1:] for sd in spans_data if sd.get("came_of_it")}
        llm_calls: List[LlmCallRecord] = []
        trace_spans: List[TraceSpan] = []
        # Manifest auto-detection: the agent's first call, else one a tool made for it.
        models: Dict[bool, Dict[str, Any]] = {}

        for outer_id, group in llm_groups.items():
            sd = _merge_llm_spans(group)
            if sd.get("model_name"):
                models.setdefault(outer_id in for_a_tool, {
                    "provider": sd.get("provider"),
                    "model": sd.get("model_name"),
                    "temperature": sd.get("temperature"),
                })
            latency_ms = None
            if sd.get("started_at") and sd.get("ended_at"):
                latency_ms = int((sd["ended_at"] - sd["started_at"]).total_seconds() * 1000)

            llm_calls.append(LlmCallRecord(
                span_id=self._nearest_ancestor_span(outer_id, span_uuids),
                # Ingest rejects the WHOLE trace over one nameless call
                # ("llm_calls[i]: 'model_name' is required"), and a wrapper that
                # exposes neither `.model` nor `LLMMetadata.model_name` is a
                # real shape. Record the call under a placeholder rather than
                # lose the run; the manifest still sees no model (it reads
                # span_data, which stays None) so nothing declares "unknown".
                model_name=sd.get("model_name") or "unknown",
                provider=sd.get("provider"),
                rendered_input=sd.get("rendered_input"),
                output=(
                    {"role": "assistant", "content": sd.get("output_text") or ""}
                    if sd.get("output_text") or sd.get("tool_calls") else None
                ),
                tool_calls=[asked(*call) for call in sd.get("tool_calls") or []],
                input_tokens=sd.get("input_tokens"),
                output_tokens=sd.get("output_tokens"),
                cache_read_tokens=sd.get("cache_read_tokens"),
                cache_creation_tokens=sd.get("cache_creation_tokens"),
                temperature=sd.get("temperature"),
                latency_ms=latency_ms,
                status=Status.SUCCESS if sd["status"] == "success" else Status.ERROR,
                started_at=sd.get("started_at"),
                ended_at=sd.get("ended_at"),
            ))

        for sd in spans_data:
            if sd["id"] in llm_ids:
                continue
            span_type = {
                "query": SpanType.AGENT,
                "retrieve": SpanType.RETRIEVAL,
                "synthesize": SpanType.OTHER,
                "embed": SpanType.OTHER,
                "llm": SpanType.LLM,
            }.get(sd.get("span_type", "other"), SpanType.OTHER)
            # A tool's step goes by the tool's own name. A tool that wraps another runs it in a step below its own.
            tool = sd.get("tool_name")
            if tool and tool not in {self._spans.get(sid, {}).get("tool_name") for sid in self._ancestors(sd["id"])}:
                span_type = SpanType.TOOL

            trace_spans.append(TraceSpan(
                id=span_uuids[sd["id"]],
                parent_span_id=self._nearest_ancestor_span(sd["id"], span_uuids),
                span_type=span_type,
                name=tool if tool and span_type == SpanType.TOOL else sd.get("name", "unknown"),
                status=Status.SUCCESS if sd["status"] == "success" else Status.ERROR,
                started_at=sd.get("started_at"),
                ended_at=sd.get("ended_at"),
                input_preview=sd.get("input_preview"),
                output_preview=sd.get("output_preview"),
            ))

        # A tool's failure is told to the agent, which goes on. One that ends the run
        # reaches the steps above it.
        has_error = any(sd["status"] == "error" for sd in spans_data if sd["id"] not in for_a_tool)
        ended_by = root_data.get("output_preview") if root_data.get("status") == "error" else None
        answer = None if ended_by else root_data.get("answer")

        # Register/version the manifest before building the trace so the trace
        # carries the resulting manifest_id. The id comes back as a RETURN
        # VALUE rather than off an instance slot: two lanes flushing at once
        # both wrote that slot, and the second overwrote the first between its
        # own write and its read, so a trace shipped another agent's manifest.
        agent_name = self._agent_for(root_id)
        manifest_id = self._maybe_register_manifest(models.get(False) or models.get(True), agent_name)

        trace = RunTrace(
            id=uuid4(),
            agent_name=agent_name,
            status=Status.ERROR if has_error else Status.SUCCESS,
            source_type=source_of_a_run(),
            started_at=root_data.get("started_at"),
            ended_at=root_data.get("ended_at"),
            user_input_preview=root_data.get("input_preview"),
            final_output_preview=answer[:_PREVIEW_MAX] if answer else None,
            final_output=answer[:FINAL_OUTPUT_MAX_CHARS] if answer else None,
            error_message=ended_by,
            spans=trace_spans,
            llm_calls=llm_calls,
            manifest_id=manifest_id,
            parent_trace_id=self._tree_parents.get(root_id),
        )

        if self.on_trace is not None:
            from .otel import _notify_trace_observer

            _notify_trace_observer(self.on_trace, trace)
        _config.submit_trace(client, trace)
        logger.debug(
            "LlamaIndex trace flushed: %s (%d spans, %d LLM calls)",
            str(trace.id)[:8], len(trace_spans), len(llm_calls),
        )

    def _maybe_register_manifest(
        self, seen_model: Optional[Dict[str, Any]], agent_name: str,
    ) -> Optional[str]:
        """Give this run a manifest_id — without inventing a model change.

        LlamaIndex span handlers surface model/retriever spans (not a single
        agent config object), so the manifest is model-centric — enough for
        manifest diff/compat gating to engage where model drift matters.

        A bare `retrieve()` legitimately uses no model, so there is nothing to
        auto-detect — yet ingest requires a manifest_id, so skipping
        registration lost every such trace to a 400. The trap is the obvious
        repair: registering a model-LESS manifest and later a model-FUL one
        does not read as "we learned the model", it reads as
        ``model_runtime: provider '' → 'openai'``, which the diff engine
        classifies breaking/major and answers with "replay every historical
        trace". Absent and empty are the same thing to that engine — it
        substitutes ``{}`` for a missing surface — so no payload shape can
        express "nothing to declare". The only representation that means it is
        *not re-declaring*:

          1. the model sticks for the life of the handler, so a model-less tree
             between two queries reuses the manifest it already has;
          2. with nothing observed yet, adopt the manifest the agent ALREADY
             has on the backend rather than minting a model-less one — this is
             what stopped every fresh process reverting the agent to its
             model-less v1 and back again;
          3. only a brand-new agent, whose first traced run genuinely observed
             no model, registers the minimal manifest — the honest floor, and
             the backend's own completeness_warnings already names it.

        Every decision above is per-AGENT, not per-handler. The manifest hash
        does not include the agent name, so with one shared hash slot a second
        agent's structurally identical snapshot looked like a repeat: it never
        registered, and its traces carried the FIRST agent's manifest_id.

        Thread-safe; only calls the backend when the manifest hash changes.

        Returns:
            The manifest id to stamp on this run's trace, or None when tracing
            is off. Returned rather than stashed on ``self`` because two lanes
            flush concurrently and the second would overwrite the first's id
            between its own write and its read.
        """
        from . import _config

        if not _config._is_enabled():
            return None

        from .schema.manifest import ManifestTracker

        with self._manifest_lock:
            if seen_model and seen_model.get("model"):
                self._seen_models[agent_name] = seen_model

            known_model = self._seen_models.get(agent_name)
            if known_model is None and not _config.declared(agent_name):
                # Nothing to declare — reuse, never re-declare.
                if agent_name in self._manifest_confirmed:
                    return self._manifest_ids.get(agent_name)
                adopted = self._adopt_existing_manifest(agent_name)
                if adopted:
                    return adopted

            models = {"default": known_model} if known_model else None
            snapshot = _config.version_of(agent_name, models=models)
            tracker = self._manifest_trackers.get(agent_name)
            if tracker is None:
                tracker = self._manifest_trackers[agent_name] = ManifestTracker()
            registered = tracker.id_of(snapshot)
            if registered:
                # Same agent, same structure — already registered. Not always the latest
                # one: an agent that goes back to a model goes back to that version.
                self._manifest_ids[agent_name] = registered
                return registered
            try:
                client = _config._get_client()
                manifest_id = client.register_manifest(snapshot).get("manifest_id", snapshot.id)
                self._remember_version(snapshot, manifest_id)
                logger.info(
                    "Registered LlamaIndex manifest %s for %s (hash=%s)",
                    manifest_id, agent_name, snapshot.manifest_hash[:12],
                )
                return manifest_id
            except Exception as exc:
                logger.warning(
                    "Failed to register LlamaIndex manifest for %s, continuing",
                    agent_name, exc_info=True,
                )
                # The tracker learns nothing, so the agent's next tree tries again.
                manifest_id = _config.version_refused(snapshot, exc, self._remember_version)
                self._manifest_ids[agent_name] = self._manifest_id = manifest_id
                return manifest_id

    def _remember_version(self, snapshot: Any, manifest_id: str) -> None:
        """The platform stored this version: the agent's next tree doesn't register it again."""
        from .schema.manifest import ManifestTracker

        with self._manifest_lock:
            self._manifest_trackers.setdefault(
                snapshot.agent_name, ManifestTracker()).registered_as(snapshot, manifest_id)
            self._manifest_ids[snapshot.agent_name] = self._manifest_id = manifest_id
            self._manifest_confirmed.add(snapshot.agent_name)

    def _adopt_existing_manifest(self, agent_name: str) -> Optional[str]:
        """Ride the agent's current manifest instead of declaring a new one.

        Called only when this process has observed no model for this agent.
        Registering a model-less manifest here would hash-match the agent's OWN
        earlier model-less version, which the backend treats as a revert: it
        reactivates that version and supersedes the live one — then the first
        query in the same process flips it straight back. Every fresh process
        did that round trip, and each flip counts as a detected change.

        One attempt per AGENT per handler, best-effort: on any failure we fall
        through to registering, which is still better than losing the trace.

        Returns:
            The adopted manifest id, or None if there was nothing to adopt.
        """
        if agent_name in self._adoption_probed:
            return None
        self._adoption_probed.add(agent_name)

        from . import _config

        try:
            client = _config._get_client()
            listing = client.list_manifests(agent_name=agent_name, limit=20)
            active = next(
                (m for m in (listing.get("manifests") or []) if m.get("status") == "active"),
                None,
            )
            manifest_id = (active or {}).get("id")
        except Exception:
            logger.debug(
                "Could not look up an existing manifest for %s; registering one",
                agent_name, exc_info=True,
            )
            return None

        if not manifest_id:
            return None

        self._manifest_ids[agent_name] = manifest_id
        self._manifest_confirmed.add(agent_name)
        self._manifest_id = manifest_id
        logger.info(
            "Reusing existing manifest %s for %s (this run declared no model)",
            manifest_id, agent_name,
        )
        return manifest_id

    def _cleanup_tree(self, root_id: str) -> None:
        """Remove all spans belonging to a tree.

        Pops ``_tree_agents`` in lockstep with ``_trees``: run identity that
        outlived the run would be one dict entry leaked per request, and these
        adapters run inside long-lived web servers.
        """
        span_ids = self._trees.pop(root_id, [])
        self._tree_agents.pop(root_id, None)
        self._tree_parents.pop(root_id, None)
        self._deferred_roots.discard(root_id)
        finalizer = self._llm_stream_roots.pop(root_id, None)
        if finalizer is not None:
            finalizer.detach()  # shipped another way (close(), a dropped root)
        for sid in span_ids:
            self._spans.pop(sid, None)
            self._parents.pop(sid, None)


# ── Helper functions ─────────────────────────────────────────────


#: What one LLM call was billed for its prompt. Read, merged and recorded as a unit.
_PROMPT_COUNT_FIELDS = ("input_tokens", "cache_read_tokens", "cache_creation_tokens")


def _merge_llm_spans(group: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collapse one instrumented LLM call — wrapper plus inner call — into one.

    ``group[0]`` is the outermost span; the rest are the inner calls it
    delegates to, which is where the token counts land. Fill each field from
    the first member that has it, so the merged record is the union of both
    halves.

    The wall clock spans the whole group rather than just the outermost span:
    a STREAMED call's inner span is stamped with the moment the last token
    arrived (from the LLM end event), which is well after the wrapper returned
    its generator, so taking the wrapper's clock alone reported a 3ms call for
    a multi-second stream.

    The prompt counts — input, cache read, cache write — come together from
    one member, the first with an input count, so they never mix two
    providers' conventions (see ``_read_llm_result``).
    """
    merged = dict(group[0])
    for field in ("model_name", "provider", "output_tokens",
                  "temperature", "rendered_input", "output_text", "tool_calls"):
        if merged.get(field) is None:
            for sd in group[1:]:
                if sd.get(field) is not None:
                    merged[field] = sd[field]
                    break
    prompt_source = next((sd for sd in group if sd.get("input_tokens") is not None), None)
    if prompt_source is not None:
        for field in _PROMPT_COUNT_FIELDS:
            merged[field] = prompt_source.get(field)
    starts = [sd["started_at"] for sd in group if sd.get("started_at")]
    ends = [sd["ended_at"] for sd in group if sd.get("ended_at")]
    if starts:
        merged["started_at"] = min(starts)
    if ends:
        merged["ended_at"] = max(ends)
    if any(sd.get("status") == "error" for sd in group):
        merged["status"] = "error"
    return merged


# LlamaIndex's own base classes are the ground truth for "what kind of thing
# is this span". A class NAME cannot answer it: "ollama", "cohere", "mistral",
# "groq", "bedrock" and "vertex" contain none of the substrings the old
# heuristic looked for, so every one of those LLM calls was filed as a generic
# span, never reached llm_calls, and left the agent's manifest permanently
# model-less.
#
# (module, attribute, span type). Order matters: embeddings are resolved before
# LLMs so an embedding model can never land in llm_calls, and retriever /
# synthesizer come before query engine because a query engine composes them.
# Modules a given llama-index-core doesn't ship are skipped, not raised.
_SPAN_BASE_SPECS = (
    ("llama_index.core.base.embeddings.base", "BaseEmbedding", "embed"),
    ("llama_index.core.base.llms.base", "BaseLLM", "llm"),
    ("llama_index.core.base.base_retriever", "BaseRetriever", "retrieve"),
    ("llama_index.core.response_synthesizers.base", "BaseSynthesizer", "synthesize"),
    ("llama_index.core.base.base_query_engine", "BaseQueryEngine", "query"),
    ("llama_index.core.chat_engine.types", "BaseChatEngine", "query"),
    ("llama_index.core.agent.workflow.base_agent", "BaseWorkflowAgent", "query"),
    ("llama_index.core.tools.types", "BaseTool", "tool"),
)

#: The type of a model object's step that asks the model nothing.
_PREPARES_A_CALL = "prepare"

_span_bases: Optional[List[Tuple[type, str]]] = None


def _span_base_classes() -> List[Tuple[type, str]]:
    """(base class, span type) pairs, resolved from llama-index-core once."""
    global _span_bases
    if _span_bases is None:
        import importlib

        resolved: List[Tuple[type, str]] = []
        for module_path, attr, span_type in _SPAN_BASE_SPECS:
            try:
                base = getattr(importlib.import_module(module_path), attr)
            except Exception:
                continue
            if isinstance(base, type):
                resolved.append((base, span_type))
        _span_bases = resolved
    return _span_bases


def _classify_span(instance: Optional[Any]) -> str:
    """Classify a span type from the LlamaIndex instance.

    Structural (base-class ancestry) first, name heuristic only as a fallback
    for objects that are not LlamaIndex types at all — duck-typed wrappers,
    test doubles, and integrations that predate the base classes.
    """
    if instance is None:
        return "other"

    for base, span_type in _span_base_classes():
        try:
            if isinstance(instance, base):
                return span_type
        except TypeError:  # pragma: no cover - exotic metaclass
            continue

    return _classify_span_by_name(instance)


def _classify_span_by_name(instance: Any) -> str:
    """Last-resort classification from the class name."""
    cls_name = type(instance).__name__.lower()

    if "query" in cls_name or "queryengine" in cls_name:
        return "query"
    if "retriev" in cls_name:
        return "retrieve"
    if "synth" in cls_name or "responsesynthesizer" in cls_name:
        return "synthesize"
    if "embed" in cls_name:
        return "embed"
    # Embeddings are matched above, so the broad provider substrings here can't
    # swallow OpenAIEmbedding / GoogleGenAIEmbedding. The current Google LLM class
    # is `GoogleGenAI` (module llama_index.llms.google_genai) — it contains neither
    # "llm" nor "gemini", so without "google"/"genai" its synthesis calls would
    # classify as "other" and never land in llm_calls.
    if ("llm" in cls_name or "openai" in cls_name or "anthropic" in cls_name
            or "gemini" in cls_name or "google" in cls_name or "genai" in cls_name):
        return "llm"
    if "agent" in cls_name:
        return "query"

    return "other"


def _is_setup_tree(spans_data: List[Dict[str, Any]]) -> bool:
    """True for a tree that is index-time plumbing rather than an agent run.

    ``VectorStoreIndex.from_documents`` drives the node parser and the
    embedding model directly, so every index build lands TWO parentless trees —
    ``SentenceSplitter.__call__`` and ``<Embedding>.get_text_embedding_batch``.
    Shipping those as ``source_type="production"`` inflated the agent's run
    count and, worse, handed them to the compatibility engine as replay
    episodes (a real report scored "keep 2" entirely off index-build traces).

    Deliberately conservative: a run is a tree that queries, retrieves,
    synthesizes or calls a model, and ONE such span anywhere in the tree keeps
    it — so `retriever.retrieve()` and `llm.complete()`, which are runs with no
    query engine above them, still ship.
    """
    return not any(
        sd.get("is_llm_call") or sd.get("span_type") in _RUN_SPAN_TYPES
        for sd in spans_data
    )


# The dispatcher builds every span id as f"{Class}.{method}-{uuid4()}"
# (llama_index_instrumentation/dispatcher.py), so the id carries the METHOD the
# class name alone leaves out — without it a 12-span RAG tree reads as
# "RetrieverQueryEngine, RetrieverQueryEngine, VectorIndexRetriever,
# VectorIndexRetriever, …".
_SPAN_ID_UUID_SUFFIX = re.compile(
    r"-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _tool_name(tool: Any) -> Optional[str]:
    try:
        name = tool.metadata.name
    except Exception:
        return None
    return name if isinstance(name, str) and name else None


def _get_span_name(
    instance: Optional[Any], bound_args: Any, span_id: Optional[str] = None
) -> str:
    """Get a human-readable name for a span."""
    if span_id:
        name, replaced = _SPAN_ID_UUID_SUFFIX.subn("", span_id)
        if replaced and name:
            return name

    if instance is not None:
        return type(instance).__name__

    if bound_args is not None and hasattr(bound_args, "__name__"):
        return bound_args.__name__

    return "LlamaIndexOperation"


# Integration packages are named for their provider — llama_index.llms.ollama,
# llama_index.llms.bedrock_converse, … — so the module path names any provider
# the list below has never heard of. Checked AFTER the explicit list, never
# before: the list's answers are already in registered manifests, and swapping
# "google" for "google_genai" under a live agent would itself diff as a
# breaking provider change.
_PROVIDER_MODULE_ROOTS = (
    "llama_index.llms.",
    "llama_index.multi_modal_llms.",
    "llama_index.embeddings.",
)


def _detect_provider(instance: Any) -> Optional[str]:
    """Detect the LLM provider from a LlamaIndex LLM instance."""
    cls_name = type(instance).__name__.lower()
    module_name = type(instance).__module__ or ""

    if "openai" in cls_name or "openai" in module_name:
        return "openai"
    if "anthropic" in cls_name or "anthropic" in module_name:
        return "anthropic"
    if "gemini" in cls_name or "google" in cls_name or "genai" in cls_name or "google" in module_name:
        return "google"
    if "cohere" in cls_name or "cohere" in module_name:
        return "cohere"
    if "mistral" in cls_name or "mistral" in module_name:
        return "mistral"
    if "huggingface" in cls_name or "hf" in cls_name:
        return "huggingface"
    if "ollama" in cls_name or "ollama" in module_name:
        return "ollama"

    for root in _PROVIDER_MODULE_ROOTS:
        if module_name.startswith(root):
            provider = module_name[len(root):].split(".", 1)[0]
            if provider:
                return provider

    return None


_PREVIEW_MAX = 300
_TOOL_RESULT_MAX_CHARS = 2000


def _truncate(text: str, max_len: int = _PREVIEW_MAX) -> Optional[str]:
    if len(text) > max_len:
        text = text[:max_len] + "…"
    return text if text else None


#: Values ``str()`` renders as themselves. Anything else in a sequence is an
#: object whose ``str()`` is a constructor repr, not content.
_PRIMITIVES = (str, int, float, bool, bytes)


def _message_text(message: Any) -> Optional[str]:
    """The text of one chat message, without stringifying the object.

    ``str(ChatMessage(...))`` is ``"user: Please look up …"`` on some versions
    and a full pydantic repr on others; neither is the message, and the second
    is what a consumer reading ``rendered_input[i].content`` would be shown.
    """
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    chunks: List[str] = []
    for block in getattr(message, "blocks", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            chunks.append(text)
    joined = "\n".join(chunks)
    return joined or None


def _asked_for(message: Any) -> List[Tuple[Optional[str], str, Dict[str, Any]]]:
    """The tools a chat message asks for: each call's id, the tool's name and its inputs by name.

    LlamaIndex keeps them in the message's blocks, and :func:`_message_text` reads only words. Until 2026-12-24
    a turn that asked for a tool was recorded as an answer of nothing.
    """
    calls = []
    for block in getattr(message, "blocks", None) or []:
        if getattr(block, "block_type", None) != "tool_call":
            continue
        args = block.tool_kwargs
        if isinstance(args, str):  # as the provider streamed it
            try:
                args = json.loads(args or "{}")
            except ValueError:
                pass
        calls.append((block.tool_call_id, block.tool_name, dict(args) if isinstance(args, Mapping) else {"input": args}))
    return calls


def _node_text(obj: Any) -> Optional[str]:
    """The text of a LlamaIndex node (``TextNode``, ``NodeWithScore``, …).

    Every node type in the retrieval path implements ``get_content()``. Without
    this a retriever span's preview is ``[NodeWithScore(node=TextNode(id_='…',
    embedding=None, …`` — a pydantic repr of the retrieved chunk, in the one
    field a reader opens to see WHAT was retrieved.
    """
    getter = getattr(obj, "get_content", None)
    if not callable(getter):
        return None
    try:
        text = getter()
    except Exception:  # pragma: no cover - node types with required kwargs
        return None
    return text if isinstance(text, str) and text.strip() else None


def _is_exhaustible(obj: Any) -> bool:
    """True for one-shot iterators — reading them once destroys them."""
    if isinstance(obj, (str, bytes, bytearray)):
        return False
    if inspect.isgenerator(obj) or inspect.isasyncgen(obj):
        return True
    return hasattr(obj, "__next__") or hasattr(obj, "__anext__")


def _is_streaming_response(obj: Any) -> bool:
    """True for LlamaIndex's streaming response wrappers.

    Uses ``dir()`` rather than ``getattr`` on purpose: reading some of these
    attributes is itself the destructive act.
    """
    try:
        names = dir(obj)
    except Exception:  # pragma: no cover - hostile __dir__
        return False
    return "response_gen" in names or "chat_stream" in names


def _live_stream_gen(obj: Any) -> Optional[Any]:
    """The still-unconsumed generator on a streaming response, if any.

    Only reads ``__dict__`` — that both avoids triggering a property getter and
    guarantees the attribute is one we can swap a pass-through wrapper into
    (``StreamingAgentChatResponse.response_gen`` is a read-only property, so it
    is correctly skipped).
    """
    state = getattr(obj, "__dict__", None)
    if not isinstance(state, dict):
        return None
    if state.get("response_txt"):
        return None  # already materialized by its owner
    gen = state.get("response_gen")
    if gen is None or not _is_exhaustible(gen):
        return None
    return gen


def _collect_stream_chunk(chunks: List[str], chunk: Any) -> None:
    """Accumulate one streamed chunk's text, as much of it as a run keeps."""
    if sum(len(c) for c in chunks) > FINAL_OUTPUT_MAX_CHARS:
        return
    try:
        if isinstance(chunk, str):
            text = chunk
        else:
            # ChatResponse/CompletionResponse chunks carry the incremental
            # token on `.delta`; `.text`/`.message` hold the running total.
            text = getattr(chunk, "delta", None)
            if text is None:
                return
        chunks.append(str(text))
    except Exception:  # pragma: no cover
        pass


class _StreamTee:
    """Pass-through wrapper around a streamed response's generator.

    Yields every chunk unchanged and in order — the app must not be able to
    tell it is being traced — while accumulating the text preview and calling
    ``on_done`` exactly once when the stream ends: exhausted, errored, or
    abandoned.

    Deliberately an ITERATOR CLASS rather than a generator function. A
    generator that is never started does not run its ``finally`` when closed,
    so a stream the caller never touched would silently never flush its trace;
    ``__del__`` fires either way.
    """

    __slots__ = ("_gen", "_on_done", "_chunks", "_done", "_parent")

    def __init__(self, gen: Any, on_done: Any, parent: Optional[Tuple[Any, str]] = None) -> None:
        self._parent = parent
        self._gen = gen
        self._on_done = on_done
        self._chunks: List[str] = []
        self._done = False

    def __iter__(self) -> "_StreamTee":
        return self

    def __next__(self) -> Any:
        token = _stream_parent.set(self._parent)
        try:
            chunk = next(self._gen)
        except BaseException:
            self._finish()
            raise
        finally:
            _stream_parent.reset(token)
        _collect_stream_chunk(self._chunks, chunk)
        return chunk

    def close(self) -> None:
        closer = getattr(self._gen, "close", None)
        if closer is not None:
            closer()
        self._finish()

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        try:
            self._on_done(self._chunks)
        except Exception:  # pragma: no cover - may run during interpreter GC
            pass

    def __del__(self) -> None:
        try:
            self._finish()
        except Exception:  # pragma: no cover - interpreter teardown
            pass


class _AsyncStreamTee(_StreamTee):
    """Async twin of :class:`_StreamTee`."""

    __slots__ = ()

    def __aiter__(self) -> "_AsyncStreamTee":
        return self

    async def __anext__(self) -> Any:
        token = _stream_parent.set(self._parent)
        try:
            chunk = await self._gen.__anext__()
        except BaseException:
            self._finish()
            raise
        finally:
            _stream_parent.reset(token)
        _collect_stream_chunk(self._chunks, chunk)
        return chunk

    def close(self) -> None:
        # aclose() is a coroutine — calling the sync close() here would leave
        # it un-awaited. Just finish the trace.
        self._finish()

    async def aclose(self) -> None:
        closer = getattr(self._gen, "aclose", None)
        if closer is not None:
            await closer()
        self._finish()


def _rendered_input_from_bound_args(bound_args: Any) -> Optional[List[Dict[str, Any]]]:
    """The messages the model was shown, taken off the traced call's arguments.

    Handles both LLM shapes LlamaIndex traces:

    * ``chat(messages=[ChatMessage, …])`` — recorded role by role;
    * ``complete(prompt, formatted=True)`` — one rendered string. The
      ``llm_completion_callback`` wrapper binds it as ``args[0]`` rather than
      ``prompt``, so both are looked at.

    A non-string ``prompt`` (the ``predict`` wrapper is handed an unrendered
    ``PromptTemplate``) is deliberately skipped: the inner ``complete`` /
    ``chat`` span in the same group carries the rendered text, and
    ``_merge_llm_spans`` takes the first member that has it. Recording the
    template instead would put ``SelectorPromptTemplate(metadata={…}`` in the
    field a consumer reads as the prompt.
    """
    args = getattr(bound_args, "arguments", None)
    if not isinstance(args, dict):
        return None

    messages = args.get("messages")
    if messages is not None and not isinstance(messages, (str, bytes)):
        out: List[Dict[str, Any]] = []
        try:
            for message in messages:
                text, calls = _message_text(message), _asked_for(message)
                role = getattr(message, "role", None)
                role = str(getattr(role, "value", role) or "user")
                if not text and not calls and role != "tool":
                    continue
                entry: Dict[str, Any] = {"role": role, "content": text or ""}
                if calls:
                    entry["tool_calls"] = [chat_tool_call(name, args, call_id) for call_id, name, args in calls]
                answers = (getattr(message, "additional_kwargs", None) or {}).get("tool_call_id")
                if role == "tool" and answers:
                    entry["tool_call_id"] = str(answers)
                out.append(entry)
        except TypeError:  # pragma: no cover - not iterable after all
            out = []
        if out:
            return out

    candidates: List[Any] = [args.get("prompt")]
    positional = args.get("args")
    if isinstance(positional, (list, tuple)):
        candidates.extend(positional)
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return [{"role": "user", "content": value}]
    return None


def _last_question(messages: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """The last thing the user said in a request, else the last thing anybody did."""
    said = [m["content"] for m in messages or () if m["role"] == "user"] or [m["content"] for m in messages or ()]
    return said[-1] if said else None


def _given(bound_args: Any) -> Optional[str]:
    """What a traced call was given, as text: its first argument, for most.

    A workflow, and every agent of LlamaIndex is one, is asked by its start event. Its steps get an
    event each. The arguments in front of those are the machinery's own: the workflow's state, its context.
    """
    args = getattr(bound_args, "arguments", None)
    if not isinstance(args, dict):
        return _safe_preview(bound_args)
    start = args.get("start_event")
    if start is None:
        return _safe_preview(args["ev"] if args.get("ev") is not None else bound_args)
    try:
        asked = {name: getattr(start, name, None) for name in type(start).model_fields}
        asked.update(start.items())
    except Exception:  # not an event of LlamaIndex's
        return _safe_preview(start)
    history = asked.pop("chat_history", None) or ()
    if "user_msg" in asked:  # an agent; asked by the last user message when it is given only a history
        said = asked["user_msg"] or next(
            (m for m in reversed(history) if getattr(getattr(m, "role", None), "value", None) == "user"), None)
        return _truncate(said if isinstance(said, str) else _message_text(said) or "")
    given = [value for value in asked.values() if value is not None]
    return _safe_preview(next((value for value in given if isinstance(value, str) and value.strip()),
                              given[0] if given else None))


def _field(obj: Any, key: str) -> Any:
    """``obj[key]`` when ``obj`` is a mapping, else ``obj.key``; None when it has neither."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _token_count(usage: Any, *names: str) -> Optional[int]:
    """The first of ``names`` that ``usage`` holds as a whole number, else None.

    Zero is a count, not a gap, so it is not skipped for the next name. A value that is not
    an int (a mock, a string, a nested object) is no count at all.
    """
    for name in names:
        value = _field(usage, name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _is_claude(model_name: Any, raw: Any) -> bool:
    """Whether the call went to a Claude model — the span's model, else the response's.

    The platform prices a ``claude-*`` model with Anthropic's cache convention
    (backend pricing keys off the model name, after stripping a provider
    prefix such as ``anthropic/``), so that is the test here too, whatever
    binding or proxy carried the call.
    """
    for name in (model_name, _field(raw, "model")):
        if isinstance(name, str) and "claude" in name.lower():
            return True
    return False


def _prompt_counts(
    usage: Any, *, claude: bool
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """``(input_tokens, cache_read_tokens, cache_creation_tokens)`` from one usage,
    in the convention LlmCallRecord keeps for the call's provider.

    Two shapes reach here, and they place the cache in OPPOSITE ways:

    * OpenAI's — ``prompt_tokens`` (LlamaIndex's Gemini binding uses these names
      too), with any cache hit INSIDE it and reported
      again as ``prompt_tokens_details.cached_tokens``. Recorded as given:
      the cache read is a part of the input, and no write is reported
      (``decimalai/generic.py``'s documented convention). A Claude model behind
      an OpenAI-compatible proxy reports this shape too, and a Claude record
      keeps Anthropic's convention, so its read is taken out of the input
      (``anthropic_cache_split``) rather than billed a second time.
    * Anthropic's — ``input_tokens``, already the uncached remainder, with
      ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` beside it.
      Recorded as given.

    ``None`` stays ``None``: a cache count the provider did not report is not
    a cache miss.
    """
    prompt = _token_count(usage, "prompt_tokens")
    if prompt is not None:
        cached = _token_count(_field(usage, "prompt_tokens_details"), "cached_tokens")
        if claude:
            return anthropic_cache_split(prompt, cached, None)
        return prompt, cached, None
    return (
        _token_count(usage, "input_tokens"),
        _token_count(usage, "cache_read_input_tokens"),
        _token_count(usage, "cache_creation_input_tokens"),
    )


def _read_llm_result(span_data: Dict[str, Any], result: Any) -> None:
    """Fill ``span_data``'s missing completion, token counts and model from one LLM response.

    The body of ``DecimalSpanHandler._extract_llm_result``, which guards it.
    """

    def _fill(field: str, value: Any) -> None:
        if value is not None and span_data.get(field) is None:
            span_data[field] = value

    def _fill_usage(usage: Any) -> None:
        _fill("output_tokens", _token_count(usage, "completion_tokens", "output_tokens"))
        # The prompt counts are filled together, from the first usage that has an
        # input count, so a record never pairs one provider's input with another
        # convention's cache counts (see _prompt_counts).
        if span_data.get("input_tokens") is None:
            counts = _prompt_counts(usage, claude=_is_claude(span_data.get("model_name"), raw))
            if counts[0] is not None:
                for field, value in zip(_PROMPT_COUNT_FIELDS, counts):
                    span_data[field] = value

    def _fill_model(model: Any) -> None:
        if isinstance(model, str) and model:
            _fill("model_name", model)

    # What the model actually said. Read before anything else so a streamed
    # call — whose only complete response arrives on the LLM end event,
    # after the span already exited with a bare generator — still records
    # its completion.
    _fill("output_text", _response_text(result))
    _fill("tool_calls", _asked_for(getattr(result, "message", None)) or None)

    # ChatResponse / CompletionResponse — the provider's own response under
    # `.raw`: an object (openai.ChatCompletion) or a dict of one
    # (llama-index-llms-anthropic's dict(anthropic.Message), and for a stream
    # the dict of its last event, message_delta, which carries the final usage).
    raw = getattr(result, "raw", None)
    _fill_usage(_field(raw, "usage"))
    _fill_model(_field(raw, "model"))

    # LlamaIndex normalizes usage onto additional_kwargs for several
    # providers — either flat, or nested under a "usage" key. A streamed
    # Claude call also puts it on the message's additional_kwargs.
    ak = getattr(result, "additional_kwargs", None)
    if isinstance(ak, Mapping):
        _fill_usage(ak.get("usage"))
        _fill_usage(ak)
    message_ak = getattr(getattr(result, "message", None), "additional_kwargs", None)
    if isinstance(message_ak, Mapping):
        _fill_usage(message_ak.get("usage"))

    # Dict-style responses (raw HTTP payloads).
    if isinstance(result, Mapping):
        _fill_usage(result.get("usage"))
        _fill_model(result.get("model"))


def _response_text(result: Any) -> Optional[str]:
    """The completion text of an LLM response — never by consuming a stream.

    ``str(CompletionResponse(...))`` happens to be the text on some versions and
    a full repr on others, and ``str()`` on a streaming response DRAINS it, so
    every shape is read field by field.
    """
    if result is None or _is_exhaustible(result):
        return None
    if isinstance(result, str):
        return result or None
    text = _message_text(getattr(result, "message", None))
    if text:
        return text
    text = getattr(result, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    if isinstance(result, dict):
        for key in ("text", "content", "output_text"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _safe_preview(obj: Any, max_len: int = _PREVIEW_MAX, *, _depth: int = 0) -> Optional[str]:
    """Convert an object to a string preview, truncating if needed.

    A tracer must never consume what it is only observing. ``str()`` on a
    ``StreamingResponse`` runs ``__str__``, which drains ``response_gen`` into
    ``response_txt`` — the app then receives an EMPTY stream. Streams and
    one-shot iterators are therefore recognised BEFORE any stringification,
    and only text the owner has already materialized is previewed.
    """
    if obj is None:
        return None

    try:
        # Never touch a stream. (StreamingResponse / AsyncStreamingResponse /
        # StreamingAgentChatResponse, and bare ChatResponseGen generators.)
        if _is_exhaustible(obj):
            return None
        if _is_streaming_response(obj):
            state = getattr(obj, "__dict__", None) or {}
            for attr in ("response_txt", "response"):
                value = state.get(attr)
                if value:
                    return _truncate(str(value), max_len)
            return None

        # A retrieved node, or a list of them (what every retriever returns).
        # These must be rendered as their CONTENT: str() on a node is a
        # pydantic constructor repr, which is the thing C4 calls junk.
        node = _node_text(obj)
        if node is not None:
            return _truncate(node, max_len)
        if isinstance(obj, (list, tuple)) and any(
            not isinstance(item, _PRIMITIVES) for item in obj
        ):
            rendered = [
                piece for piece in (
                    _safe_preview(item, max_len, _depth=_depth + 1) for item in obj[:20]
                ) if piece
            ]
            return _truncate("\n".join(rendered), max_len)

        # Handle LlamaIndex QueryBundle
        if hasattr(obj, "query_str"):
            text = str(obj.query_str)
        # Handle LlamaIndex Response
        elif hasattr(obj, "response"):
            text = str(obj.response)
        # Handle ChatMessage
        elif hasattr(obj, "content"):
            text = str(obj.content)
        # Handle BoundArguments — preview the first argument. Recurses rather
        # than str()-ing it: a synthesizer is called WITH a streaming response.
        elif hasattr(obj, "arguments"):
            args = obj.arguments
            if not args or _depth:
                return None
            return _safe_preview(next(iter(args.values())), max_len, _depth=_depth + 1)
        else:
            text = str(obj)

        return _truncate(text, max_len)
    except Exception:
        return None


# ── Public API ───────────────────────────────────────────────────


#: What ``instrument()`` installed last.
_installed: Optional[DecimalSpanHandler] = None


def _in_a_run() -> Optional[bool]:
    """True when DecimalAI records the LlamaIndex step executing right now."""
    from llama_index_instrumentation.span import active_span_id

    return (_installed is not None and active_span_id.get() in _installed._spans) or None


def instrument(
    agent_name: Optional[str] = None,
    *,
    on_trace: Optional[Callable[[RunTrace], None]] = None,
) -> "DecimalSpanHandler":
    """Install DecimalAI as a span handler for LlamaIndex.

    Registers a ``DecimalSpanHandler`` with LlamaIndex's root
    instrumentation dispatcher. All subsequent LlamaIndex operations
    (queries, retrieval, LLM calls, synthesis) will be automatically
    captured and sent to the DecimalAI backend.

    Requires ``llama-index-core>=0.14.25``, the release this adapter is
    written and tested against; older releases are not supported.

    Call it once. LlamaIndex's dispatcher takes span handlers additively and
    never gives them back, so a second install double-traces every query from
    then on — it is not the way to run a second agent. To serve more than one
    agent from one process, name each RUN instead (see below).

    Args:
        agent_name: The name runs are filed under when nothing names them.
            Defaults to the agent ``decimalai.init()`` named (or
            ``DECIMAL_AGENT_NAME``), then ``"llamaindex-agent"``.
        on_trace: Called with a copy of each run's finished trace, before it is
            sent: ``trace.id`` is what :func:`decimalai.eval` takes. An error in
            it is logged, and the run and its trace go on. Use this call in
            place of ``init(llamaindex=True)``, not beside it.

    Returns:
        The ``DecimalSpanHandler`` instance.

    Raises:
        ImportError: If ``llama-index-core`` is not installed.

    Example::

        import decimalai
        decimalai.init(api_key="...")

        from decimalai.llamaindex import instrument
        instrument(agent_name="my-rag-agent")

        # All LlamaIndex operations are now traced
        from llama_index.core import VectorStoreIndex
        index = VectorStoreIndex.from_documents(docs)
        response = index.as_query_engine().query("What is X?")

    Several agents in one process — name the run, not the install::

        from decimalai.providers import agent_run

        with agent_run("support-rag"):
            support_engine.query("...")     # filed under support-rag

        with agent_run("billing-rag"):
            billing_engine.query("...")     # filed under billing-rag

    The scope is per-context, so concurrent runs in threads or asyncio tasks
    each keep their own name and their own manifest. LlamaIndex's native
    ``instrument_tags({"agent_name": ...})`` works the same way and wins over
    the run scope when both are set.
    """
    try:
        from llama_index.core.instrumentation import get_dispatcher
    except ImportError:
        raise ImportError(
            "This integration requires llama-index-core>=0.14.25, and "
            "llama_index.core.instrumentation could not be imported. Install "
            "or upgrade with: pip install -U \"decimalai[llamaindex]\" "
            "\"llama-index-core>=0.14.25\""
        )

    from ._config import default_agent_name

    global _installed
    handler = DecimalSpanHandler(agent_name=default_agent_name(agent_name))
    handler.on_trace = on_trace
    dispatcher = get_dispatcher()
    dispatcher.add_span_handler(handler)
    _install_llm_event_handler(dispatcher, handler)
    _installed = handler

    logger.info(
        "DecimalAI LlamaIndex span handler installed (agent_name=%s)",
        handler.agent_name,
    )
    return handler


def _install_llm_event_handler(dispatcher: Any, handler: DecimalSpanHandler) -> None:
    """Also listen for LlamaIndex's LLM *end* events.

    Token usage is not on the traced function's return value for a STREAMED
    call: ``llm.stream_chat`` returns a generator, and LlamaIndex fires
    ``LLMChatEndEvent`` with the finished response only once the caller has
    consumed the stream — after the span exited with nothing to read. The event
    carries the ``span_id`` it belongs to, so the usage can still be stamped on
    the right span.

    The end event is also what ships a bare stream's trace (``llm.stream_chat()``
    with nothing around it), and ``ExceptionEvent`` ships one that raised
    mid-stream as a failure.

    Best-effort: a llama-index-core without these events keeps the
    return-value extraction and simply reports no tokens for streamed calls.
    """
    try:
        from llama_index.core.instrumentation.event_handlers import BaseEventHandler
        from llama_index.core.instrumentation.events.llm import (
            LLMChatEndEvent,
            LLMCompletionEndEvent,
        )
    except Exception:
        logger.debug(
            "LlamaIndex LLM end events unavailable; streamed calls will report "
            "no token counts", exc_info=True,
        )
        return
    try:
        from llama_index.core.instrumentation.events.exception import ExceptionEvent
    except Exception:  # pragma: no cover - present in every supported core
        ExceptionEvent = None  # type: ignore[assignment, misc]

    end_events = (LLMChatEndEvent, LLMCompletionEndEvent)

    class DecimalLLMEventHandler(BaseEventHandler):  # type: ignore[misc, valid-type]
        @classmethod
        def class_name(cls) -> str:
            return "DecimalLLMEventHandler"

        def handle(self, event: Any, **kwargs: Any) -> None:
            if isinstance(event, end_events):
                handler.record_llm_result(
                    getattr(event, "span_id", None), getattr(event, "response", None)
                )
            elif ExceptionEvent is not None and isinstance(event, ExceptionEvent):
                handler.record_llm_exception(
                    getattr(event, "span_id", None), getattr(event, "exception", None)
                )

    try:
        dispatcher.add_event_handler(DecimalLLMEventHandler())
    except Exception:  # pragma: no cover - handler list is model-validated
        logger.debug("Could not register the DecimalAI LLM event handler", exc_info=True)
