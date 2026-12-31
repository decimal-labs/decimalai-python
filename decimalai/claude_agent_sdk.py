"""Claude Agent SDK integration for DecimalAI.

First-class tracing for Anthropic's **Claude Agent SDK** (``claude-agent-sdk``,
import ``claude_agent_sdk``) — the agentic framework whose ``query()`` runs a
tool-use loop against the Claude Code engine. This is distinct from the raw
Anthropic Messages API (traced by ``init(anthropic=True)`` through the OTEL exporter)
and from ``decimalai.anthropic`` (whose ``agent_config()`` gives Messages API calls an
agent's prompt and skills, one run per user message).

The Claude Agent SDK exposes no global callback/plugin system: ``query()`` is an
async generator that yields ``SystemMessage`` (init) → ``AssistantMessage`` (model
turns, each with text + ``ToolUseBlock``s) → ``UserMessage`` (the matching
``ToolResultBlock``s) → ``ResultMessage`` (cumulative usage, cost, final text).
So we trace by *wrapping the stream*: pass each message through to the caller
while accumulating one DecimalAI :class:`RunTrace`, finalized when the stream
ends. The wrapper is observability-only — it never alters or swallows the
caller's messages, and an ingest failure never breaks the user's run.

Config path (saved prompt, routed skills and one trace)::

    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage
    from decimalai.claude_agent_sdk import agent_config

    support = agent_config("support", fallback="You are a helpful agent.")
    options = ClaudeAgentOptions(
        model="claude-haiku-5-5",
        tools=[],            # none of Claude Code's own tools: no shell, no files
        setting_sources=[],  # nothing from this machine's Claude settings
    )
    async with support.run(question) as run:
        async for message in run.query(options=options):
            if isinstance(message, ResultMessage):
                print(message.result)

Name the model, the tools and the settings, as above. Left out, the run takes this machine's
Claude Code setup: its default model, its own tools (shell and file access among them), and its
plugins, MCP servers and hooks.

The question reaches the model as it was written. Claude Code's own ``query()`` puts the file an
``@path`` in a prompt names into it, whatever ``tools`` says, and runs a leading ``/command``:
``run.query(options=options, verbatim_prompts=False)`` allows both, for messages you wrote. On the
tracing-only paths below, set ``ClaudeAgentOptions(verbatim_prompts=True)`` yourself.

An in-process chat uses ``support.conversation().run(question)`` instead: it
keeps its first prompt and tool schema and resumes its own Claude session.

Tracing-only path (global — every ``query()`` is traced)::

    import decimalai
    decimalai.init(claude_agent_sdk=True)   # or: from decimalai.claude_agent_sdk import instrument; instrument()

    from claude_agent_sdk import query, ClaudeAgentOptions
    async for message in query(prompt="...", options=ClaudeAgentOptions(...)):
        ...   # traced automatically

Explicit path (no monkeypatch — wrap a stream you already have)::

    from decimalai.claude_agent_sdk import trace_stream
    from claude_agent_sdk import query
    async for message in trace_stream(query(prompt="..."), agent_name="support"):
        ...

The Claude Agent SDK is Anthropic-native; the release gate pairs this adapter
with the ``anthropic`` provider only.

Native skills: Claude Code loads the skills ``decimalai skills add`` installed as a
local plugin (:func:`skills_plugin`), and the wrapped stream turns each skill the
CLI hands the model into an activation naming the version of the body it handed
over::

    from decimalai.claude_agent_sdk import skills_plugin
    options = ClaudeAgentOptions(plugins=[skills_plugin()])

Requires: ``pip install "decimalai[claude-agent-sdk]"``
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import weakref
from collections import OrderedDict
from datetime import datetime, timezone
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)
from uuid import UUID, uuid4

from . import _claude_skill_render as _render
from ._native import Load, NativeLoads, record
from ._provider_run import _enclosing_trace_id
from .schema.common import (
    CallRole,
    FinishReason,
    SourceType,
    SpanType,
    Status,
    source_of_a_run,
)
from .schema.manifest import ManifestTracker
from .schema.trace import (
    FINAL_OUTPUT_MAX_CHARS,
    LlmCallRecord,
    RunTrace,
    ToolCallRecord,
    TraceSpan,
)

logger = logging.getLogger("decimalai.claude_agent_sdk")

# ── Module-level manifest state (mirrors openai_agents.py) ─────────
# A manifest is registered once per distinct (agent, tools, prompt, model,
# subagents) shape and reused across traces until that shape changes.
_manifest_tracker = ManifestTracker()
_manifest_id: Optional[str] = None
_manifest_lock = threading.RLock()

# Per-agent manifest id + hash. `_manifest_id` alone is a single process-global
# slot, and `ManifestTracker` is a single slot whose stored hash does NOT
# include the agent name — so in a process running two differently-named agents
# the second agent deduped against the first and its traces were stamped with
# the FIRST agent's manifest id. The manifest→trace join then attributes one
# agent's runs to another agent's contract. Key both by agent_name;
# `_manifest_id` is kept as the last-registered value for back-compat with
# callers (and tests) that read it.
_manifest_ids: Dict[str, str] = {}
_manifest_hashes: Dict[str, str] = {}


def _remember_version(snapshot: Any, manifest_id: str) -> None:
    """The platform stored this version: the agent's next trace doesn't register it again."""
    global _manifest_id

    with _manifest_lock:
        _manifest_ids[snapshot.agent_name] = _manifest_id = manifest_id
        _manifest_hashes[snapshot.agent_name] = snapshot.manifest_hash


# Set by instrument(); the fallback agent_name when a wrapped stream supplies none.
_install_agent_name: Optional[str] = None
_query_patched = False
#: `instrument(on_trace=...)`: given a copy of each finished trace.
_on_trace: Optional[Callable[[RunTrace], None]] = None
# The streams a patched `query()` gave out, each with the one it reads and what it was told. Somebody
# who passes one to `trace_stream()` traces the run themselves, so it isn't traced a second time.
_traced_by_itself: "weakref.WeakKeyDictionary[Any, Dict[str, Any]]" = weakref.WeakKeyDictionary()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _preview(obj: Any, max_len: int = 500) -> Optional[str]:
    """Best-effort string preview of a tool input/result (dict, list, or str)."""
    if obj is None:
        return None
    try:
        text = obj if isinstance(obj, str) else str(obj)
    except Exception:
        return None
    text = text.strip()
    if not text:
        return None
    return (text[:max_len] + "…") if len(text) > max_len else text


def _text_content(value: Any) -> str:
    """Flatten a message/block payload down to the TEXT the model saw.

    ``str(value)`` is the wrong last resort here: a list of SDK block objects
    stringifies to ``[TextBlock(text='…')]``, and a consumer reading
    ``rendered_input[i].content`` to show the conversation would get a Python
    repr instead of the prompt. Walk the shapes the Claude wire format actually
    uses (str, block dicts, lists of either, objects carrying ``.text``) and
    only fall back to ``str`` for a genuine scalar.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "content", "thinking"):
            if key in value:
                nested = _text_content(value[key])
                if nested:
                    return nested
        return ""
    if isinstance(value, (list, tuple)):
        parts = [_text_content(v) for v in value]
        return "\n".join(p for p in parts if p)
    for attr in ("text", "content", "thinking"):
        if hasattr(value, attr):
            nested = _text_content(getattr(value, attr))
            if nested:
                return nested
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _display(value: Any) -> Any:
    """The most readable form of ``value`` that is still not a Python repr.

    Text if there is text; otherwise a JSON dump (structured content still
    carries the information, and a consumer can read it); otherwise the value
    itself for ``_preview`` to stringify.
    """
    text = _text_content(value)
    if text:
        return text
    if isinstance(value, (dict, list, tuple)):
        try:
            # `default` never emits `<pkg.Class object at 0x…>`: a repr in a
            # preview is exactly what the contract calls junk.
            return json.dumps(value, default=lambda o: type(o).__name__)
        except Exception:
            return None
    return value


def _transcript_text(messages: List[Dict[str, Any]], max_len: int = 500) -> Optional[str]:
    """A ``role: text`` preview of the conversation as rendered to the model."""
    lines: List[str] = []
    for entry in messages:
        text = _text_content(entry.get("content"))
        if text:
            lines.append(f"{entry.get('role', 'user')}: {text}")
    return _preview("\n".join(lines), max_len)


def _opt(options: Any, name: str) -> Any:
    """Read a ``ClaudeAgentOptions`` field (dataclass or dict), never raising."""
    if options is None:
        return None
    if isinstance(options, dict):
        return options.get(name)
    return getattr(options, name, None)


class _Usage(NamedTuple):
    """One usage frame, kept SPLIT — see :func:`_extract_usage`."""

    input_tokens: Optional[int]
    output_tokens: Optional[int]
    cache_read_tokens: Optional[int]
    cache_creation_tokens: Optional[int]


def _extract_usage(usage: Any) -> _Usage:
    """Split a ResultMessage/AssistantMessage usage payload into four counts.

    Claude reports Anthropic-shaped token names (``input_tokens`` /
    ``output_tokens`` / ``cache_read_input_tokens`` /
    ``cache_creation_input_tokens``), as a dict from the CLI JSON or as an
    object.

    BEHAVIOUR CHANGE (2026-08-22) — ``input_tokens`` MEANS SOMETHING NEW HERE.
    ---------------------------------------------------------------------
    This function used to return ONE input number:

        inp += cache_read_input_tokens + cache_creation_input_tokens

    i.e. the effective context size, chosen for parity with the OpenAI handler
    (whose ``prompt_tokens`` already includes cached tokens). It now returns
    ``input_tokens`` EXACTLY as Anthropic reported it — the UNCACHED REMAINDER —
    and carries the two cache counts as their own fields.

    Why the fold had to go: DecimalAI injects a query-routed skill menu at
    position ZERO of the system prompt, and it is rebuilt per query. Varying
    bytes at position zero defeat a provider's prefix cache for EVERYTHING
    behind them, so a customer's otherwise-cacheable system prompt becomes a
    full miss on every call. That is a cost regression DecimalAI causes, and
    the folded number is precisely the number that cannot show it: a call that
    went from 180k cached + 4k fresh to 184k fresh sums to 184k either way.
    Summing three counts is not lossy-but-cheap, it is lossy in the one
    dimension the product exists to measure.

    What downstream changes, checked before landing:
      * ``LlmCallRecord.input_tokens`` on the Claude path drops by the cached
        amount — a warm Claude Code run now reads as a few-K-token call, which
        is what the provider actually charged fresh input for.
      * The platform's ``estimate_cost`` (input+output rates only, no cache
        rate) therefore ESTIMATES LOWER on this path than it did. That is a
        known, deliberate consequence: the old number over-billed cache reads
        at ~10x their real rate, and there is no honest cache rate to apply
        until ``MODEL_PRICING`` grows one. Cost is not silently patched here.
      * ``_ingest_result``'s remainder allocation sums ``input_tokens`` across
        turns; both sides of that comparison move together, so it is unaffected.
      * The conformance driver (tests/conformance/drivers/claude_agent_sdk.py)
        emits per-turn usage with no cache fields, so the contract's
        "input_tokens is a positive int" row is unchanged.

    Do NOT add these back together to get "total input". On Anthropic they are
    additive to ``input_tokens``; on OpenAI ``cached_tokens`` is already inside
    it. A provider-blind sum is wrong for one of them.
    """
    if usage is None:
        return _Usage(None, None, None, None)

    def _field(name: str) -> Optional[int]:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        # `bool` is a subclass of `int`; True must not become a token count of 1.
        if isinstance(value, bool):
            return None
        return value if isinstance(value, int) else None

    return _Usage(
        input_tokens=_field("input_tokens"),
        output_tokens=_field("output_tokens"),
        # Reported 0 is KEPT as 0 (a measured cache miss), not normalised to
        # None (never measured). The distinction survives all the way into the
        # platform's `llm_call.cache_read_tokens` column.
        cache_read_tokens=_field("cache_read_input_tokens"),
        cache_creation_tokens=_field("cache_creation_input_tokens"),
    )


#: The tool an agent starts a sub-agent with, and the kind Claude Code starts when the call names none.
_STARTS_A_SUB_AGENT = ("Agent", "Task")
_SUB_AGENT_BY_DEFAULT = "general-purpose"
#: The model named on a message Claude Code wrote itself: a refused request's error, a command's output.
_NO_MODEL = "<synthetic>"


#: What each sub-agent still at work was given, by the call that started it. In a conversation it can go
#: on while the next question is answered, and that answer's stream then holds its turns.
_still_at_work: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
#: Output tokens by model that a session had counted by its last result here. Claude Code counts
#: them over the whole session: its earlier turns, in whichever process they ran.
_session_output: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
_MOST_REMEMBERED = 1_000


def _remember(kept: "OrderedDict[str, Any]", key: str, value: Any) -> None:
    kept.pop(key, None)
    kept[key] = value  # the newest is last
    while len(kept) > _MOST_REMEMBERED:
        kept.popitem(last=False)


class _Conversation:
    """What one agent of the run was told and said: the agent itself, or a sub-agent it started."""

    __slots__ = ("agent_name", "model", "under", "messages", "reports")

    def __init__(
        self, agent_name: str, under: UUID, *,
        model: Optional[str] = None, system: Any = None, asked: Any = None,
    ):
        self.agent_name = agent_name
        self.model = model  # the one it was last seen on, for a request that is refused
        self.under = under  # the step its turns hang off: the run's, or the call that started it
        # The conversation AS RENDERED to the model, grown message by message.
        # Snapshotted onto each LlmCallRecord.rendered_input, so a trace carries
        # the prompt the turn actually saw rather than nothing at all.
        self.messages: List[Dict[str, Any]] = [
            {"role": role, "content": text} for role, text in (("system", system), ("user", asked))
            if isinstance(text, str) and text.strip()
        ]
        self.reports: List[str] = []  # what came back from the background and is not read yet

    def read(self) -> None:
        """It reads on: what it was told, and with that the reports that wait for it."""
        self.messages += [{"role": "user", "content": report} for report in self.reports]
        self.reports.clear()


class _RunState:
    """Per-stream trace accumulator. One ``query()`` invocation → one RunTrace."""

    __slots__ = (
        "trace_id", "agent_name", "parent_trace_id",
        "started_at", "ended_at", "user_input_preview", "final_output_preview", "final_output",
        "llm_calls", "spans", "pending_tools", "main", "sub_agents", "delegated", "asked_in", "at_work",
        "in_background", "root_span", "saw_turn_usage", "answered", "reported", "written", "cost", "turns", "generated",
        "status", "error_message", "session_id", "init_data", "options", "finalized",
        "native", "skill_calls", "config_run",
    )

    def __init__(
        self,
        *,
        agent_name: Optional[str],
        parent_trace_id: Optional[str],
        user_input: Optional[str],
        options: Any,
    ):
        from ._config import default_agent_name

        self.trace_id: UUID = uuid4()
        self.agent_name = (
            agent_name or _install_agent_name or default_agent_name() or "claude-agent"
        )
        self.parent_trace_id = parent_trace_id or _enclosing_trace_id()
        self.started_at = _now()
        self.ended_at: Optional[datetime] = None
        self.user_input_preview = _preview(user_input) if isinstance(user_input, str) else None
        self.final_output_preview: Optional[str] = None
        # The whole answer, up to FINAL_OUTPUT_MAX_CHARS: checks and the platform's judges read it.
        self.final_output: Optional[str] = None
        self.llm_calls: List[LlmCallRecord] = []
        self.spans: List[TraceSpan] = []
        # tool_use_id -> (ToolCallRecord, TraceSpan, started_at); closed by the
        # matching ToolResultBlock in the following UserMessage.
        self.pending_tools: Dict[str, Tuple[ToolCallRecord, TraceSpan, datetime]] = {}
        # The run's root span. Every LLM turn hangs off it, and every tool span
        # hangs off the turn that asked for the tool, so the waterfall shows the
        # shape of the run instead of a flat list of tool calls.
        self.root_span = TraceSpan(
            span_type=SpanType.AGENT,
            name="claude_agent_sdk.query",
            started_at=self.started_at,
            input_preview=self.user_input_preview,
        )
        self.main = _Conversation(
            self.agent_name, self.root_span.id, model=_opt(options, "model"),
            system=_opt(options, "system_prompt"), asked=user_input)
        # The sub-agents' conversations, by the id of the tool call that started each one: every
        # message of theirs names it. `delegated` holds the ids of their model calls.
        self.sub_agents: Dict[str, _Conversation] = {}
        self.delegated: Set[UUID] = set()
        # Whose conversation each tool call is part of, and the calls whose sub-agent or command is
        # still at work. One that goes on after its call was answered is in the background: when it
        # is over Claude Code wakes the agent, which then answers again.
        self.asked_in: Dict[str, _Conversation] = {}
        self.at_work: Set[str] = set()
        self.in_background = False
        # True once any AssistantMessage reported its own per-turn usage, which
        # makes the ResultMessage's CUMULATIVE totals a double count.
        self.saw_turn_usage = False
        self.answered = False  # a ResultMessage came, and the agent has said nothing since
        # Each ResultMessage's usage, and the output tokens by model since the session's last one.
        self.reported: List[_Usage] = []
        self.written: Dict[str, int] = {}
        self.cost: Optional[float] = None
        # message_id -> the request's (record, span, transcript entry). The CLI streams ONE
        # API request as several AssistantMessages, one per content block, all carrying
        # the request's id and its usage; see `_ingest_assistant`.
        self.turns: Dict[str, Tuple[LlmCallRecord, TraceSpan, Dict[str, Any]]] = {}
        # LlmCallRecord.id -> characters the request generated (thinking, text and tool
        # input), the weights `_ingest_result` splits the run's output tokens by.
        self.generated: Dict[UUID, int] = {}
        self.status: Status = Status.SUCCESS
        self.error_message: Optional[str] = None
        self.session_id: Optional[str] = None
        # Raw `init` SystemMessage data — manifest fallback when options omit a field.
        self.init_data: Dict[str, Any] = {}
        self.options = options
        self.finalized = False
        self.config_run: Any = None
        # The skills Claude Code itself listed and delivered on this run.
        self.native = NativeLoads()
        # (skill, args) of each `Skill` call, newest last: the delivered body that
        # follows names neither, so it is matched back to its call by folder name. A call
        # without args has "" (the CLI fills the body with ""); None means args that were
        # not a string.
        self.skill_calls: List[Tuple[Optional[str], Optional[str]]] = []


#: The runs whose messages are being read right now.
_reading: Set[_RunState] = set()


def _in_a_run() -> Optional[bool]:
    """True while DecimalAI records a run of this SDK.

    Any run of the process: the SDK calls a tool from a task of its own, which need not have
    been started inside the run, so nothing there says which run it is for.
    """
    return any(not state.finalized for state in tuple(_reading)) or None


# ── Message ingestion ──────────────────────────────────────────────
#
# We dispatch on ``type(message).__name__`` (a string) rather than importing
# claude_agent_sdk's classes, so ``import decimalai.claude_agent_sdk`` never
# requires the SDK to be installed — and the unit suite can drive synthetic
# messages whose classes simply share these names.

def _ingest_message(state: _RunState, message: Any) -> None:
    """Fold one streamed message into the run state. Best-effort: a malformed
    message is logged and skipped, never propagated into the caller's stream."""
    try:
        kind = type(message).__name__
        if kind == "SystemMessage":
            _ingest_system(state, message)
        elif kind == "AssistantMessage":
            _ingest_assistant(state, message)
        elif kind == "UserMessage":
            _ingest_user(state, message)
        elif kind == "ResultMessage":
            _ingest_result(state, message)
        elif kind == "TaskStartedMessage":
            _ingest_task_started(state, message)
        elif kind == "TaskNotificationMessage":
            _ingest_task_over(state, message)
    except Exception:
        logger.debug(
            "claude_agent_sdk: failed to ingest %s (non-fatal)",
            type(message).__name__, exc_info=True,
        )


def _ingest_system(state: _RunState, message: Any) -> None:
    if getattr(message, "subtype", None) != "init":
        return
    state.main.read()  # it comes again each time Claude Code wakes the agent
    data = getattr(message, "data", None)
    if isinstance(data, dict):
        state.init_data = data
        if state.session_id is None:
            state.session_id = data.get("session_id")
        _note_listed(state, data)


# ── Native skill loads ──────────────────────────────────────────────
#
# What the host stream shows of a skill load (claude-agent-sdk 0.2.166, CLI 2.1.299),
# measured against the real CLI: the `Skill` ToolUseBlock; a UserMessage whose
# ToolResultBlock says only "Launching skill: <plugin>:<name>"; then a UserMessage
# of its own, linked to nothing, whose one TextBlock is
#
#     Base directory for this skill: <abs folder>
#
#     <the SKILL.md body, frontmatter removed, as the CLI rewrote it>
#
# The CLI rewrites every body it delivers: it fills `$ARGUMENTS`, `$0`, `$1`, ... with the
# call's args (the empty string when there are none), appends "\n\nARGUMENTS: <args>"
# when no placeholder took them, and fills `${CLAUDE_SKILL_DIR}` and its other variables;
# `decimalai._claude_skill_render` has the rules. A body that quotes a "$12" fee is a
# different body once a long args fills `$12`, so its hash names no version, and the
# version is found by redoing the rewrite on the locked body (`_renders`). A repeat call
# in one session either delivers the body again after a "(Re-invocation ...)" note or
# says "already loaded above" and delivers nothing. A slash command in the prompt is
# expanded before the stream starts, so it never shows up here.

#: The line the CLI puts before every skill body it hands the model.
_SKILL_HEADER = "Base directory for this skill:"
_SKILL_TOOL = "Skill"
#: `Skill` calls remembered per run; only the newest few can still be awaiting a body.
_SKILL_CALLS_KEPT = 32


def _blocks(content: Any) -> List[Any]:
    """A UserMessage's content as a list (the SDK types it ``str | list``)."""
    if isinstance(content, str):
        return [content]
    return content if isinstance(content, list) else []


def _block_text(block: Any) -> Optional[str]:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        text = block.get("text") if block.get("type", "text") == "text" else None
    elif type(block).__name__ == "TextBlock":
        text = getattr(block, "text", None)
    else:
        return None
    return text if isinstance(text, str) else None


def _skill_call_for(state: _RunState,
                    folder: str) -> Optional[Tuple[Optional[str], Optional[str]]]:
    """``(skill, args)`` of the newest `Skill` call for ``folder``, consumed; None when
    this stream showed no such call.

    Newest first: an earlier call that got "already loaded" delivered nothing and
    must not lend its args to a later delivery.
    """
    for i in range(len(state.skill_calls) - 1, -1, -1):
        skill, args = state.skill_calls[i]
        if isinstance(skill, str) and skill.rsplit(":", 1)[-1] == folder:
            del state.skill_calls[i]
            return skill, args
    return None


#: The args the CLI appended to a body that took none of them, for a call not shown.
_APPENDED = re.compile(r"\n\s*ARGUMENTS: ([^\n]*)\Z")


def _without_arguments(body: str, args: Optional[str], shown: bool = True) -> str:
    """The body as the skill holds it, when the CLI only appended the call's args after it
    (a body with no placeholder). ``args`` None with ``shown``: args that were not a string."""
    trimmed = body.rstrip()
    if not shown:
        # No call to read the args from (a call this stream did not show).
        match = _APPENDED.search(trimmed)
        return trimmed[: match.start()] if match else body
    if args:
        tail = _render.appended(args).rstrip()
        if trimmed.endswith(tail):
            return trimmed[: -len(tail)]
    return body


def _plugin_root(state: _RunState, base_dir: str) -> Optional[str]:
    """The path of the plugin the skill folder is in, as the init message lists it."""
    best: Optional[str] = None
    for plugin in state.init_data.get("plugins") or []:
        path = plugin.get("path") if isinstance(plugin, dict) else None
        if not (isinstance(path, str) and os.path.isabs(path)):
            continue
        root = path.rstrip("/\\") or path
        if base_dir.startswith(root + os.sep) and (best is None or len(root) > len(best)):
            best = root
    return best


def _project_dirs(state: _RunState) -> List[str]:
    """``${CLAUDE_PROJECT_DIR}`` as the CLI fills it: its working directory with symlinks
    resolved (measured), and as given in case it is not."""
    cwd = state.init_data.get("cwd") or _opt(state.options, "cwd") or os.getcwd()
    cwd = str(cwd)
    real = os.path.realpath(cwd)
    return [real] if real == cwd else [real, cwd]


def _renders(state: _RunState, delivered: str, base_dir: str, args: Optional[str],
             shown: bool) -> Optional[Callable[[str, Mapping[str, Any]], bool]]:
    """Whether the CLI's rewrite of a stored body is ``delivered``: the check
    ``decimalai._native`` runs on the locked body when no version has the delivered hash."""
    from skillevaluation import skillfmt

    if shown:
        if args is None:
            return None
        options = [args]
    else:
        # A call this stream did not show: no args, or the ones the CLI appended.
        match = _APPENDED.search(delivered.rstrip())
        options = [""] + ([match.group(1)] if match else [])
    want = skillfmt.body_sha256(delivered)

    def renders(body: str, frontmatter: Mapping[str, Any]) -> bool:
        names = _render.argument_names(frontmatter)
        plugin_root, project_dirs = _plugin_root(state, base_dir), _project_dirs(state)
        for each in options:
            for out in _render.renderings(
                    body, each, names=names, skill_dir=base_dir, plugin_root=plugin_root,
                    project_dirs=project_dirs, session_id=state.session_id):
                if skillfmt.body_sha256(out) == want:
                    return True
        return False

    return renders


def _note_skill_delivery(state: _RunState, text: str) -> None:
    """Record one skill body the CLI handed the model. Never raises."""
    try:
        first, _, rest = text.partition("\n")
        base_dir = first[len(_SKILL_HEADER):].strip()
        if not base_dir:
            return
        call = _skill_call_for(state, os.path.basename(base_dir.rstrip("/\\")))
        name, args = call if call is not None else (None, None)
        from .skillpkg.identity import current_index

        record(
            Load(framework="claude-agent-sdk", name=name,
                 body=_without_arguments(rest, args, shown=call is not None),
                 path=base_dir,
                 renders=_renders(state, rest, base_dir, args, shown=call is not None)),
            loads=state.native,
            # The project the skill folder is in. The CLI may run elsewhere than this
            # process (`ClaudeAgentOptions(cwd=...)`), so the working directory is not it.
            index=current_index(base_dir),
        )
    except Exception:  # noqa: BLE001 - observing must never break the user's run
        logger.debug("claude_agent_sdk: could not record a skill load", exc_info=True)


def _note_listed(state: _RunState, init: Dict[str, Any]) -> None:
    """Record the DecimalAI skills in the CLI's skill catalog. Never raises.

    ``init.skills`` is every skill the CLI knows, Claude Code's own and other
    plugins' included; only the locked ones are named, by their wire name, because
    a name the lock does not hold says nothing the platform can attribute. A
    user-only skill (``invocation: user``) is left out: Claude Code keeps it from
    the model. The CLI also trims the model's listing to a budget the host cannot
    see, so under a tight budget this can name a skill the model was not shown.
    """
    try:
        names = [n for n in init.get("skills") or [] if isinstance(n, str)]
        if not names:
            return
        from .skillpkg import lock as _lock
        from .skillpkg.identity import current_index
        from .skillpkg.project import Project

        listed: List[str] = []
        for plugin in init.get("plugins") or []:
            path = plugin.get("path") if isinstance(plugin, dict) else None
            if not (isinstance(path, str) and os.path.isabs(path) and os.path.isdir(path)):
                continue
            index = current_index(path)
            if not index:
                continue
            entries = _lock.locked_entries(Project.find(path)) or {}
            for name in names:
                skill = index.by_plugin_name(name)
                entry = entries.get(skill.install_name) if skill is not None else None
                if skill is not None and (entry or {}).get("invocation") != "user":
                    listed.append(skill.wire_name)
        state.native.listed(listed)
    except Exception:  # noqa: BLE001
        logger.debug("claude_agent_sdk: could not read the skill listing", exc_info=True)


def _start_sub_agent(state: _RunState, call_id: str, given: Mapping[str, Any]) -> _Conversation:
    """Open the conversation of the sub-agent that tool call ``call_id`` starts."""
    kind = str(given.get("subagent_type") or _SUB_AGENT_BY_DEFAULT)
    agents = _opt(state.options, "agents")
    definition = agents.get(kind) if isinstance(agents, dict) else None
    model = _opt(definition, "model")
    call = state.pending_tools.get(call_id)
    state.sub_agents[call_id] = talk = _Conversation(
        kind, call[1].id if call else state.root_span.id, model=model if model != "inherit" else None,
        system=_opt(definition, "prompt"), asked=given.get("prompt"))
    _remember(_still_at_work, call_id, {"subagent_type": kind, "prompt": given.get("prompt")})
    return talk


def _conversation_of(state: _RunState, message: Any) -> _Conversation:
    """Whose turn a message is: the agent's, or that of the sub-agent whose start it names."""
    call_id = getattr(message, "parent_tool_use_id", None)
    if not call_id:
        return state.main
    return state.sub_agents.get(call_id) or _start_sub_agent(state, call_id, _still_at_work.get(call_id) or {})


def _ingest_task_started(state: _RunState, message: Any) -> None:
    """A sub-agent or a command has started. Claude Code says here which sub-agent it is, also
    when the call named none or was a skill's that runs in an agent of its own."""
    data = getattr(message, "data", None) or {}
    call_id, kind = data.get("tool_use_id"), data.get("subagent_type")
    if data.get("is_backgrounded"):
        state.in_background = True
    if not call_id:
        return
    state.at_work.add(call_id)
    known = state.sub_agents.get(call_id)
    if kind and (known is None or known.agent_name != kind):
        _start_sub_agent(state, call_id, data)


def _ingest_task_over(state: _RunState, message: Any) -> None:
    """A sub-agent or a command is done. Its report waits for the one that asked for it, unless
    that one waited itself: then it is in the tool's result."""
    call_id, report = getattr(message, "tool_use_id", None), getattr(message, "summary", None)
    state.at_work.discard(call_id)  # type: ignore[arg-type]
    _still_at_work.pop(call_id, None)  # type: ignore[arg-type]
    if report and call_id not in state.pending_tools:
        state.asked_in.get(call_id, state.main).reports.append(str(report))  # type: ignore[arg-type]


def _note_answer(state: _RunState, text: Optional[str]) -> None:
    state.final_output_preview = text[:500] if text else None
    state.final_output = text[:FINAL_OUTPUT_MAX_CHARS] if text else None


def _ingest_assistant(state: _RunState, message: Any) -> None:
    """One model REQUEST = one LlmCallRecord. Its ToolUseBlocks become tool_calls
    on the record and open TOOL spans that the following UserMessage's
    ToolResultBlocks close.

    A request is not an AssistantMessage. The CLI streams one API request as one
    AssistantMessage PER CONTENT BLOCK (thinking, then text, then each tool use),
    every one carrying the request's ``message_id`` and the same ``usage``
    (measured: claude-agent-sdk 0.2.166, CLI 2.1.299, claude-haiku-4-5). Counting
    each frame as a call recorded a two-request run as five calls with the input
    and cache tokens repeated per frame. Frames that share an id are folded into
    the call the first one opened; a frame with no id is its own call, as before.

    A request the API refused arrives as a message of Claude Code's own: ``error`` says
    what kind of refusal, the text why.
    """
    talk = _conversation_of(state, message)
    if talk is state.main:
        state.answered = False
    model = getattr(message, "model", None)
    refused = getattr(message, "error", None)
    content = getattr(message, "content", None) or []
    text_parts: List[str] = []
    tool_uses: List[Tuple[Optional[str], Optional[str], Any]] = []
    generated = 0
    for block in content:
        bkind = type(block).__name__
        if bkind == "TextBlock":
            txt = getattr(block, "text", None)
            if txt:
                text_parts.append(txt)
                generated += len(txt)
        elif bkind == "ToolUseBlock":
            tinput = getattr(block, "input", None)
            tool_uses.append((getattr(block, "id", None), getattr(block, "name", None), tinput))
            generated += len(_display(tinput) or "")
        elif bkind == "ThinkingBlock":
            # Not traced as content, but the model generated it: it counts toward the
            # request's share of the run's output tokens.
            thought = getattr(block, "thinking", None)
            generated += len(thought) if isinstance(thought, str) else 0

    if model and model != _NO_MODEL:
        talk.model = str(model)
    elif refused:
        model = talk.model or state.main.model or state.init_data.get("model")
    elif model:  # no model was asked: Claude Code answered by itself, a slash command for one
        if talk is state.main and text_parts:
            _note_answer(state, "\n".join(text_parts))
        return

    turn_usage = _extract_usage(getattr(message, "usage", None))
    mid = getattr(message, "message_id", None)
    turn = state.turns.get(mid) if isinstance(mid, str) and mid else None
    if turn is not None:
        rec, llm_span, turn_entry = turn
        # The same request's usage again. Fields only ever grow within a request, so
        # keep the largest seen rather than adding.
        for field in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
            value = getattr(turn_usage, field)
            if value is not None and (getattr(rec, field) is None or value > getattr(rec, field)):
                setattr(rec, field, value)
        state.generated[rec.id] = state.generated.get(rec.id, 0) + generated
        _add_to_turn(state, talk, rec, llm_span, turn_entry, text_parts, tool_uses)
        return

    started = _now()
    # What this turn was shown: everything in its conversation BEFORE it.
    rendered_input = [dict(entry) for entry in talk.messages]
    # Per-turn usage. The CLI reports usage on every assistant frame, so each
    # model turn can carry its own token counts; ResultMessage.usage is the
    # run TOTAL and is only a fallback (see _ingest_result).
    # Keyed on input/output only, exactly as before the cache split landed:
    # `saw_turn_usage` gates the run-total REDISTRIBUTION below, and only
    # input/output are ever redistributed. Widening it to "any of the four"
    # would let a frame carrying cache counts but no input/output suppress the
    # run-total fallback and leave the trace with no token counts at all.
    if turn_usage.input_tokens is not None or turn_usage.output_tokens is not None:
        state.saw_turn_usage = True

    # One span per model turn, hung off the run root (a sub-agent's off the call that
    # started it), sharing the LLM call's span_id so the call and the span are the same
    # node in the waterfall.
    llm_span = TraceSpan(
        parent_span_id=talk.under,
        span_type=SpanType.LLM,
        name=str(model) if model else "llm",
        started_at=started,
        ended_at=started,
        input_preview=_transcript_text(rendered_input),
    )
    rec = LlmCallRecord(
        span_id=llm_span.id,
        agent_name=talk.agent_name,
        call_role=CallRole.RESPONDER,
        provider="anthropic",
        model_name=str(model) if model else None,
        rendered_input=rendered_input or None,
        finish_reason=FinishReason.STOP,
        # Verbatim from the provider — `input_tokens` is Anthropic's UNCACHED
        # remainder and the two cache counts sit alongside it, never folded in.
        input_tokens=turn_usage.input_tokens,
        output_tokens=turn_usage.output_tokens,
        cache_read_tokens=turn_usage.cache_read_tokens,
        cache_creation_tokens=turn_usage.cache_creation_tokens,
        started_at=started,
        ended_at=started,
    )
    state.spans.append(llm_span)
    state.llm_calls.append(rec)
    if talk is not state.main:
        state.delegated.add(rec.id)
    if refused:
        why = "\n".join(text_parts) or str(refused)
        rec.status = llm_span.status = Status.ERROR
        rec.finish_reason = FinishReason.ERROR
        rec.output = {"error": why}
        llm_span.output_preview = _preview(why)
        if talk is state.main:  # the ResultMessage has the last word
            state.status, state.error_message = Status.ERROR, why
        return
    turn_entry: Dict[str, Any] = {"role": "assistant", "content": ""}
    talk.messages.append(turn_entry)
    state.generated[rec.id] = generated
    if isinstance(mid, str) and mid:
        state.turns[mid] = (rec, llm_span, turn_entry)
    _add_to_turn(state, talk, rec, llm_span, turn_entry, text_parts, tool_uses)


def _add_to_turn(
    state: _RunState,
    talk: _Conversation,
    rec: LlmCallRecord,
    llm_span: TraceSpan,
    turn_entry: Dict[str, Any],
    text_parts: List[str],
    tool_uses: List[Tuple[Optional[str], Optional[str], Any]],
) -> None:
    """Fold one frame's text and tool uses into the request's call, span and
    entry in its conversation."""
    if text_parts:
        text = "\n".join(p for p in [turn_entry.get("content") or "", *text_parts] if p).strip()
        turn_entry["content"] = text
        if text:
            rec.output = {"role": "assistant", "content": text}
            llm_span.output_preview = _preview(text)
            # The agent's last text so far; ResultMessage.result overrides at finalize.
            if talk is state.main:
                _note_answer(state, text)
    if tool_uses:
        # A request that asks for tools is planning; a pure-text request is responding.
        rec.call_role = CallRole.PLANNER
        rec.finish_reason = FinishReason.TOOL_CALLS
    for tid, tname, tinput in tool_uses:
        name = str(tname) if tname else "tool"
        if name == _SKILL_TOOL and isinstance(tinput, dict):
            args = tinput.get("args")
            args = "" if args is None else args
            state.skill_calls.append(
                (tinput.get("skill"), args if isinstance(args, str) else None))
            del state.skill_calls[:-_SKILL_CALLS_KEPT]
        tc = ToolCallRecord(tool_name=name, args=tinput if isinstance(tinput, dict) else {})
        rec.tool_calls.append(tc)
        turn_entry.setdefault("tool_calls", []).append(
            {"id": tid, "name": name, "arguments": tinput if isinstance(tinput, dict) else {}}
        )
        span = TraceSpan(
            # The tool was requested BY this model turn — parent it there, not
            # at the root, so a multi-turn run reads as a tree.
            parent_span_id=llm_span.id,
            span_type=SpanType.TOOL,
            name=name,
            started_at=_now(),
            input_preview=_preview(tinput),
        )
        state.spans.append(span)
        if tid:
            state.pending_tools[tid] = (tc, span, _now())
            state.asked_in[tid] = talk
            if name in _STARTS_A_SUB_AGENT and isinstance(tinput, dict):
                _start_sub_agent(state, tid, tinput)
        else:
            # No id to match a result against — close the span now.
            span.ended_at = _now()


def _ingest_user(state: _RunState, message: Any) -> None:
    """A streamed UserMessage carries the ToolResultBlocks for the prior turn's
    tool calls. (The initial user prompt is the input, not a streamed message.)
    It also carries the skill bodies the CLI hands the model (see `_SKILL_HEADER`)."""
    content = getattr(message, "content", None)
    for block in _blocks(content):
        text = _block_text(block)
        if text is not None and text.startswith(_SKILL_HEADER):
            _note_skill_delivery(state, text)
    if not isinstance(content, list):
        return
    talk = _conversation_of(state, message)
    for block in content:
        if type(block).__name__ != "ToolResultBlock":
            continue
        tuid = getattr(block, "tool_use_id", None)
        pending = state.pending_tools.pop(tuid, None) if tuid else None
        if pending is None:
            continue
        tc, span, started = pending
        if tc.tool_name == _SKILL_TOOL:
            # Today the body arrives in a message of its own, above; a CLI that puts
            # it in the tool result instead is read the same way.
            delivered = _text_content(getattr(block, "content", None))
            if delivered.startswith(_SKILL_HEADER):
                _note_skill_delivery(state, delivered)
        ended = _now()
        result_content = getattr(block, "content", None)
        tc.result = result_content
        tc.latency_ms = int((ended - started).total_seconds() * 1000)
        span.ended_at = ended
        span.output_preview = _preview(_display(result_content))
        # A tool's is_error marks that tool/span ERROR, but does NOT fail the run:
        # the agent may recover and still succeed. ResultMessage.is_error is the
        # authoritative run status.
        is_error = bool(getattr(block, "is_error", False))
        if is_error:
            tc.status = Status.ERROR
            span.status = Status.ERROR
        # The result goes back to the model as a user turn (Anthropic wire
        # shape), so the NEXT turn's rendered_input must contain it.
        talk.messages.append({
            "role": "user",
            "content": _text_content(result_content),
            "tool_use_id": tuid,
            **({"is_error": True} if is_error else {}),
        })
        if tuid in state.at_work:  # answered, and it goes on
            state.in_background = True
    talk.read()


def _model_key(name: Any) -> str:
    """A model's name without its build date and without Claude Code's context mark (``[1m]``)."""
    return re.sub(r"-\d{8}$", "", str(name).split("[")[0])


def _note_output_by_model(state: _RunState, message: Any) -> None:
    """Add what each model wrote since the session's last result: ``usage`` counts the agent's own
    requests, ``model_usage`` the sub-agents' too."""
    used, session = getattr(message, "model_usage", None), getattr(message, "session_id", None)
    if not isinstance(used, dict) or not isinstance(session, str):
        return
    before = _session_output.get(session)
    now: Dict[str, int] = {}
    for model, counts in used.items():  # one model comes twice, with the context mark and without
        now[_model_key(model)] = now.get(_model_key(model), 0) + int((counts or {}).get("outputTokens") or 0)
    _remember(_session_output, session, now)
    if before is None and (_opt(state.options, "resume") or _opt(state.options, "continue_conversation")):
        return  # a session begun elsewhere: this turn's part of its count is not known
    for model, count in now.items():
        since = count - (before or {}).get(model, 0)
        state.written[model] = state.written.get(model, 0) + max(0, since)


def _reported(state: _RunState, field: str) -> Optional[int]:
    """One usage field over the run's results; None when none reported it."""
    known = [value for value in (getattr(usage, field) for usage in state.reported) if value is not None]
    return sum(known) if known else None


def _own_calls(state: _RunState) -> List[LlmCallRecord]:
    return [call for call in state.llm_calls if call.id not in state.delegated]


def _share_out(state: _RunState, calls: List[LlmCallRecord], remainder: int) -> None:
    """Add ``remainder`` output tokens across ``calls``, weighted by what each
    request generated (evenly when nothing was measured), in whole tokens that sum
    to exactly ``remainder``."""
    weights = [state.generated.get(c.id, 0) for c in calls]
    if sum(weights) <= 0:
        weights = [1] * len(calls)
    total = sum(weights)
    shares = [remainder * w // total for w in weights]
    # Largest fractional parts first get the tokens integer division left over.
    leftover = remainder - sum(shares)
    order = sorted(range(len(calls)), key=lambda i: (remainder * weights[i]) % total, reverse=True)
    for i in order[:leftover]:
        shares[i] += 1
    for call, share in zip(calls, shares):
        if share:
            call.output_tokens = (call.output_tokens or 0) + share


def _ingest_result(state: _RunState, message: Any) -> None:
    """The agent's turn is over. A run holds several when work went on in the background: the last decides."""
    state.ended_at, state.answered = _now(), True
    if state.session_id is None:
        state.session_id = getattr(message, "session_id", None)
    result_text = getattr(message, "result", None)
    result_text = result_text if isinstance(result_text, str) and result_text else None
    if getattr(message, "is_error", False):
        # Which error the run ended on: what the CLI says of it, else the kind ("error_max_turns", ...).
        # A refused request has the kind "success" and says why in the result's text.
        errors, kind = getattr(message, "errors", None), getattr(message, "subtype", None)
        said = "; ".join(str(error) for error in errors) if isinstance(errors, list) else ""
        detail = said or (kind if isinstance(kind, str) and kind != "success" else None) or _preview(result_text)
        state.status = Status.ERROR
        state.error_message = f"the Claude Agent SDK run ended in an error: {detail or 'no detail given'}"
        _note_answer(state, None)
    else:
        state.status, state.error_message = Status.SUCCESS, None
        if result_text:
            _note_answer(state, result_text)
    state.reported.append(_extract_usage(getattr(message, "usage", None)))
    _note_output_by_model(state, message)
    state.cost = getattr(message, "total_cost_usd", None)
    if not state.in_background:
        _spread_usage(state)


def _spread_usage(state: _RunState) -> None:
    """Put the results' totals on the model calls they are the totals of. Safe to repeat."""
    if not (state.reported and state.llm_calls):
        return
    run_usage, own, cost = state.reported[-1], _own_calls(state), state.cost
    if not state.saw_turn_usage:
        inp, out = run_usage.input_tokens, run_usage.output_tokens
        # Nothing reported per-turn usage, so the run totals are all there is:
        # attach them to the final LLM call, as this adapter always has.
        last = state.llm_calls[-1]
        if inp is not None:
            last.input_tokens = inp
        if out is not None:
            last.output_tokens = out
        # The cache counts come along on the same frame and are RUN TOTALS.
        # `saw_turn_usage` is keyed on input/output only, so this branch can be
        # reached while per-turn frames DID report cache counts and those are
        # already recorded on individual calls. Stamping the run total on the
        # last call as well makes any sum across calls count the cache twice.
        # So: only fall back to the totals when nothing recorded a cache count.
        # A reported 0 is written as 0 (measured cache miss); an absent field
        # leaves the record's None (never measured) alone.
        already_have_cache = any(
            c.cache_read_tokens is not None or c.cache_creation_tokens is not None
            for c in state.llm_calls
        )
        if not already_have_cache:
            if run_usage.cache_read_tokens is not None:
                last.cache_read_tokens = run_usage.cache_read_tokens
            if run_usage.cache_creation_tokens is not None:
                last.cache_creation_tokens = run_usage.cache_creation_tokens
        if cost is not None:
            last.cost_usd = cost
        return

    # Per-turn usage IS present (the CLI reports usage on every assistant
    # frame), and ResultMessage.usage is the run TOTAL — adding it to the last
    # call on top of that call's own tokens would count the run twice. Keep the
    # per-turn numbers, and only fill a turn the CLI left blank with whatever
    # the totals have not already accounted for.
    inp, out = _reported(state, "input_tokens"), _reported(state, "output_tokens")
    known_in = sum(c.input_tokens or 0 for c in own)
    for call in own:
        if call.input_tokens is None and inp is not None and inp > known_in:
            call.input_tokens = inp - known_in
            known_in = inp

    # Output is different: a frame's `output_tokens` is the count when the request's
    # stream STARTED (1 to 5), not what it produced, while input and the cache counts
    # are final from the first frame. The run total is the only real output number, so
    # the part of it the frames do not account for is shared across the requests by how
    # much each one generated. The split between requests is an estimate; the sum is
    # the provider's.
    known_out = sum(c.output_tokens or 0 for c in own)
    if out is not None and out > known_out:
        _share_out(state, own, out - known_out)
    # The sub-agents' part: what their model wrote beyond the agent's own requests.
    for model, count in state.written.items():
        on_it = [c for c in state.llm_calls if _model_key(c.model_name) == model]
        theirs = [c for c in on_it if c.id in state.delegated]
        left = count - sum(c.output_tokens or 0 for c in on_it)
        if theirs and left > 0:
            _share_out(state, theirs, left)

    # The cache counts are deliberately NOT redistributed the same way. They
    # arrive on the SAME usage object as input_tokens on every assistant frame,
    # so a turn that has input_tokens has its cache counts too; a turn that has
    # neither is a turn the CLI reported nothing for, and inventing a cache
    # split for it would be fabrication rather than inference. A per-turn
    # None here means "this turn's cache behaviour is unknown", which is the
    # honest answer and the one the platform's NULL column is built to hold.

    # ``total_cost_usd`` is also a run total. Splitting it across the turns by
    # their token share keeps per-call cost consistent with per-call tokens;
    # parking the whole run's cost on the last call (what this adapter used to
    # do) reads as one enormous final turn in any cost-by-call view.
    if cost is None:
        return
    weights = [(c.input_tokens or 0) + (c.output_tokens or 0) for c in state.llm_calls]
    total_weight = sum(weights)
    if total_weight <= 0:
        state.llm_calls[-1].cost_usd = cost
        return
    assigned = 0.0
    for call, weight in zip(state.llm_calls[:-1], weights[:-1]):
        share = cost * weight / total_weight
        call.cost_usd = share
        assigned += share
    # The remainder, so the parts always add back up to the reported total.
    state.llm_calls[-1].cost_usd = cost - assigned


# ── Manifest + finalize ─────────────────────────────────────────────

def _build_manifest(state: _RunState) -> Dict[str, Any]:
    """Manifest-relevant config from options (preferred) + the init message.

    ``shows`` names the kinds of parts this is all of, see ``_config.version_of``.
    """
    info: Dict[str, Any] = {"shows": []}
    opts = state.options
    init = state.init_data or {}

    model = _opt(opts, "model") or init.get("model")
    if model:
        info["model"] = {"name": str(model), "provider": "anthropic"}

    system_prompt = _opt(opts, "system_prompt")
    if state.config_run is not None:
        system_prompt = state.config_run._manifest_prompt
    if isinstance(system_prompt, str) and system_prompt.strip():
        info["prompts"] = {"system": system_prompt.strip()}
    elif not system_prompt and opts is not None:  # else it is Claude Code's own, with or without an addition
        info["shows"].append("prompt")

    tools = _opt(opts, "allowed_tools") or init.get("tools")
    if isinstance(tools, (list, tuple)):
        entries = [{"name": str(t)} for t in tools if t and not (
            state.config_run is not None and str(t) == "mcp__decimalai__load_skill")]
        if entries:
            info["tools"] = entries
        info["shows"].append("tools")

    agents = _opt(opts, "agents")
    if isinstance(agents, dict) and agents:
        info["subagents"] = [{"name": str(k)} for k in agents]

    return info


def _maybe_register_manifest(state: _RunState) -> Optional[str]:
    """Register the agent's manifest if its shape is new.

    Dedup is keyed by (agent_name, manifest_hash). ``ManifestTracker`` is a
    single slot and the hash it stores does not include the agent name, so two
    agents with the same shape in one process used to dedup against each other:
    the second agent registered nothing and its traces went out stamped with the
    FIRST agent's manifest id.
    """
    from . import _config

    agent = state.agent_name or "unknown"
    with _manifest_lock:
        # A caller (notably a test fixture) that swapped in a fresh
        # ManifestTracker is asking for registration state to be forgotten;
        # honour that for the per-agent maps too, or the reset is a no-op.
        # In a live process this is dead after the first registration, because
        # the tracker only has a null hash while nothing has been registered.
        if _manifest_tracker.last_hash is None and _manifest_hashes:
            _manifest_hashes.clear()
            _manifest_ids.clear()

    if not _config._is_enabled():
        return _manifest_ids.get(agent)

    man = _build_manifest(state)
    if not (man.get("tools") or man.get("prompts") or man.get("model") or man.get("subagents")
            or _config.declared(agent)):
        # Nothing structural to declare — point at whatever this agent is
        # already registered under rather than at another agent's manifest.
        return _manifest_ids.get(agent)

    snapshot = _config.version_of(
        agent,
        shows=man["shows"],
        tools=man.get("tools"),
        prompts=man.get("prompts"),
        models={"default": man["model"]} if man.get("model") else None,
        subagents=man.get("subagents"),
    )
    with _manifest_lock:
        known = _manifest_ids.get(agent)
        if known and _manifest_hashes.get(agent) == snapshot.manifest_hash:
            return known  # same agent, same shape — already registered
        _manifest_tracker.check_and_update(snapshot)
        try:
            client = _config._get_client()
            result = client.register_manifest(snapshot)
            manifest_id = result.get("manifest_id", snapshot.id)
        except Exception as exc:
            # Leave this agent's hash unset so the next trace retries; a
            # transient blip must not permanently stop it declaring a manifest.
            logger.warning(
                "decimalai: could not register %s's manifest (%s: %s); its traces "
                "are held and retried in the background.",
                agent, type(exc).__name__, str(exc)[:200],
            )
            logger.debug("Claude Agent SDK manifest registration for %s failed", agent,
                         exc_info=True)
            _manifest_hashes.pop(agent, None)
            _manifest_ids[agent] = _config.version_refused(snapshot, exc, _remember_version)
            return _manifest_ids[agent]
        _remember_version(snapshot, manifest_id)
        logger.info(
            "Registered Claude Agent SDK manifest %s for %s (hash=%s, components=%d)",
            manifest_id, agent, snapshot.manifest_hash[:12], len(snapshot.components),
        )
        return manifest_id


def _closed_spans(state: _RunState) -> List[TraceSpan]:
    """The run's spans, root first, with anything still open closed at run end.

    A tool whose result never arrived (the CLI died mid-stream, the consumer
    broke out early) leaves its span open; a span with no ``ended_at`` renders
    as a zero-width bar, which reads as "this step never happened" rather than
    "this step never finished".

    A step lasts at least as long as the steps under it, or the child outlives the parent
    in the waterfall: a tool the turn that asked for it, a sub-agent's turns its start.
    """
    ended = state.ended_at or _now()
    root = state.root_span
    root.ended_at = ended
    root.status = state.status
    if root.output_preview is None:
        root.output_preview = _preview(state.final_output_preview or state.error_message)
    spans = [root, *state.spans]
    by_id = {span.id: span for span in spans}
    for span in spans:
        if span.ended_at is None:
            span.ended_at = ended
        if span.started_at is None:
            span.started_at = state.started_at
    for span in spans:
        over = by_id.get(span.parent_span_id) if span.parent_span_id else None
        while over is not None and over.ended_at < span.ended_at:
            over.ended_at = span.ended_at
            over = by_id.get(over.parent_span_id) if over.parent_span_id else None
    return spans


def _finalize(state: _RunState) -> None:
    """Build + queue the RunTrace. Idempotent via ``state.finalized`` so the
    ResultMessage path and the stream-teardown fallback never double-send."""
    if state.finalized:
        return
    state.finalized = True

    if state.config_run is not None and state.config_run.config._keyless:
        return

    from . import _config
    if not _config._is_enabled():
        return

    if state.in_background:  # none of its results was sure to be the last
        _spread_usage(state)
    manifest_id = _maybe_register_manifest(state)
    try:
        spans = _closed_spans(state)
        trace = RunTrace(
            id=state.trace_id,
            agent_name=state.agent_name,
            parent_trace_id=state.parent_trace_id,
            session_id=state.session_id,
            status=state.status,
            source_type=source_of_a_run(),
            started_at=state.started_at,
            ended_at=state.ended_at or _now(),
            user_input_preview=state.user_input_preview,
            final_output_preview=state.final_output_preview,
            final_output=state.final_output,
            error_message=state.error_message,
            spans=spans,
            llm_calls=list(state.llm_calls),
            manifest_id=manifest_id,
        )
        try:
            # The skills Claude Code listed and handed the model on this run.
            state.native.apply(trace)
        except Exception:  # noqa: BLE001 - a trace without them beats no trace
            logger.debug("claude_agent_sdk: native skill loads not applied", exc_info=True)
        if state.config_run is not None:
            state.config_run._apply(trace)
    except Exception:
        logger.exception("Failed to build Claude Agent SDK trace %s", state.trace_id)
        return
    # An evaluation run (decimalai._evaluation): marked, kept out of the agent's own numbers, and
    # its trial gets the trace. evaluate() holds it to attach its checks' results, then sends it
    # itself, with `_submit_trace`.
    trial = getattr(state.config_run, "_evaluation", None)
    if trial is not None:
        trace.source_type = SourceType.EVALUATION
    if _on_trace is not None:
        from .otel import _notify_trace_observer

        _notify_trace_observer(_on_trace, trace)
    if trial is not None:
        try:
            if trial._take(trace):
                return
        except Exception:  # noqa: BLE001 - the trace still goes out
            logger.debug("evaluation trial did not take the trace (non-fatal)", exc_info=True)
    _submit_trace(trace)


def _submit_trace(trace: RunTrace) -> None:
    """Queue one finished trace for upload (after its agent's manifest, when the platform refused that)."""
    from . import _config

    try:
        _config.submit_trace(_config._get_client(), trace)
        logger.debug(
            "Queued Claude Agent SDK trace %s (%d spans, %d llm_calls, manifest=%s)",
            trace.id, len(trace.spans), len(trace.llm_calls), trace.manifest_id or "none",
        )
    except Exception:
        logger.exception("Failed to queue Claude Agent SDK trace %s", trace.id)


async def _finalize_off_loop(state: _RunState) -> None:
    """Finalize without blocking the event loop on manifest registration (a
    sync network round-trip), mirroring adk.py's executor hop."""
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _finalize, state)
    except RuntimeError:
        _finalize(state)


# ── Public API ──────────────────────────────────────────────────────

def skills_plugin(directory: Any = None) -> Dict[str, str]:
    """The local plugin entry that hands Claude Code the skills ``decimalai skills add``
    installed, for ``ClaudeAgentOptions(plugins=[...])``::

        from decimalai.claude_agent_sdk import skills_plugin
        options = ClaudeAgentOptions(plugins=[skills_plugin()])

    The plugin root is the project's ``.agents`` (its ``skills/`` folder is what the CLI
    loads), as an absolute path: a relative ``--plugin-dir`` loads nothing from a
    subdirectory, and says so only in the init message's ``plugin_errors``.

    Args:
        directory: where to look for the project (default: the working directory).
    """
    from .skillpkg.project import skills_dir

    return {"type": "local", "path": str(skills_dir(directory).parent)}


async def trace_stream(
    stream: AsyncIterator[Any],
    *,
    agent_name: Optional[str] = None,
    user_input: Optional[str] = None,
    parent_trace_id: Optional[str] = None,
    options: Any = None,
    _config_run: Any = None,
) -> AsyncIterator[Any]:
    """Wrap a Claude Agent SDK message stream, emitting one DecimalAI RunTrace.

    Yields every message from ``stream`` unchanged while accumulating the trace;
    finalizes (and queues the trace) when the stream ends — on normal
    completion, on an exception from the run, or on early consumer break.

    Args:
        stream: The async iterator returned by ``claude_agent_sdk.query(...)``
            (or ``ClaudeSDKClient.receive_response()``).
        agent_name: Agent label for the trace. Falls back to the global
            ``instrument()`` name, then the agent ``decimalai.init()`` named
            (or ``DECIMAL_AGENT_NAME``), then ``"claude-agent"``.
        user_input: The prompt text, for ``user_input_preview``.
        parent_trace_id: Link this run to a parent orchestrator trace. By default the
            ``decimalai.start_trace()`` it is read inside.
        options: The ``ClaudeAgentOptions`` used for the run — read for manifest
            extraction (model / system_prompt / allowed_tools / agents).
    """
    try:
        traced = _traced_by_itself.pop(stream, None)
    except TypeError:  # it can't be remembered, so it is none of those
        traced = None
    if traced is not None:
        stream = traced["stream"]
        user_input = user_input or traced["user_input"]
        options = traced["options"] if options is None else options
    state = _RunState(
        agent_name=agent_name, parent_trace_id=parent_trace_id,
        user_input=user_input, options=options,
    )
    state.config_run = _config_run
    if _config_run is not None:
        state.user_input_preview = _preview(_config_run.message)
    _reading.add(state)
    try:
        async for message in stream:
            _ingest_message(state, message)
            # With something in the background the agent may answer again: then the run is
            # over when its stream is.
            if type(message).__name__ == "ResultMessage" and not state.in_background:
                await _finalize_off_loop(state)
            yield message
        if not state.finalized:
            await _finalize_off_loop(state)
    except BaseException as exc:
        # A real error from the run → mark the trace. Not so a clean early break, or whatever ends
        # the wait for the background once the agent has answered.
        if not isinstance(exc, GeneratorExit) and not state.answered:
            state.status = Status.ERROR
            if state.error_message is None:
                state.error_message = f"{type(exc).__name__}: {exc}"
            _note_answer(state, None)
        raise
    finally:
        # Fallback for any path that didn't see a ResultMessage (exception,
        # early break, or a stream that simply ended). No-ops if already done.
        if not state.finalized:
            _finalize(state)
        _reading.discard(state)


def traced_query(
    *,
    prompt: Any,
    options: Any = None,
    agent_name: Optional[str] = None,
    parent_trace_id: Optional[str] = None,
) -> AsyncIterator[Any]:
    """Convenience wrapper around ``claude_agent_sdk.query`` with tracing.

    Equivalent to ``trace_stream(query(prompt=prompt, options=options), ...)``.
    Returns an async iterator of the same messages ``query`` yields.

    Example::

        from decimalai.claude_agent_sdk import traced_query
        async for message in traced_query(prompt="Fix the bug", agent_name="dev"):
            ...
    """
    import claude_agent_sdk

    stream = claude_agent_sdk.query(prompt=prompt, options=options)
    return trace_stream(
        stream,
        agent_name=agent_name,
        user_input=prompt if isinstance(prompt, str) else None,
        parent_trace_id=parent_trace_id,
        options=options,
    )


def instrument(
    agent_name: Optional[str] = None,
    *,
    on_trace: Optional[Callable[[RunTrace], None]] = None,
) -> None:
    """Install DecimalAI tracing globally for the Claude Agent SDK.

    Monkeypatches ``claude_agent_sdk.query`` so every call is wrapped with
    :func:`trace_stream`. Idempotent. Call before importing ``query`` by name
    (``from claude_agent_sdk import query``) so the bound symbol is the patched
    one — or just call ``query`` off the module (``claude_agent_sdk.query``).

    Args:
        agent_name: Default agent name for traces whose stream supplies none.
            Defaults to the agent ``decimalai.init()`` named (or
            ``DECIMAL_AGENT_NAME``).
        on_trace: Called with a copy of each run's finished trace, before it is
            sent and before the stream yields its ``ResultMessage``:
            ``trace.id`` is what :func:`decimalai.eval` takes. Also for the runs
            of an :func:`agent_config` agent, :func:`trace_stream` and
            :func:`traced_query`. An error in it is logged, and the run and its
            trace go on. A later call that gives none keeps it.
    """
    global _install_agent_name, _query_patched, _on_trace
    from ._config import default_agent_name

    _install_agent_name = agent_name = default_agent_name(agent_name)
    if on_trace is not None:
        _on_trace = on_trace

    if _query_patched:
        return

    try:
        import claude_agent_sdk
    except ImportError:
        logger.warning(
            "decimalai.claude_agent_sdk.instrument() called but claude-agent-sdk is "
            "not installed; tracing not active. "
            "Install it with: pip install \"decimalai[claude-agent-sdk]\""
        )
        return

    original_query = claude_agent_sdk.query

    def patched_query(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        stream = original_query(*args, **kwargs)
        prompt = kwargs.get("prompt")
        if prompt is None and args:
            prompt = args[0]
        told = {"user_input": prompt if isinstance(prompt, str) else None, "options": kwargs.get("options")}
        traced = trace_stream(stream, agent_name=_install_agent_name, **told)
        _traced_by_itself[traced] = {"stream": stream, **told}
        return traced

    patched_query.__decimalai_original__ = original_query  # type: ignore[attr-defined]
    claude_agent_sdk.query = patched_query  # type: ignore[assignment]
    _query_patched = True
    logger.info(
        "DecimalAI Claude Agent SDK tracing installed globally (agent_name=%s)",
        agent_name,
    )


# Config is lazy about the provider dependency, like this tracing module.
from ._claude_agent_config import (  # noqa: E402, F401
    ClaudeAgentConfig,
    Conversation,
    Run,
    agent_config,
)
