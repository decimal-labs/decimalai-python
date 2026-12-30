"""The Driver contract — and the registry of every framework under conformance.

A driver's ONLY job is to run its framework's documented snippet against a stub
model, pointed at the probe. It declares which contract items apply to it, and
that is the whole of its authority: a driver contains **no assertions**. If a
framework seems to need its own assertion, the contract is wrong — fix
``contract.py``, not the driver.

Adding a framework
------------------
1. Write ``drivers/<name>.py``: a stub model, a ``run(ctx)`` that executes the
   documented snippet, and a module-level ``DRIVER = Driver(...)``.
2. Add the module name to ``DRIVER_MODULES`` below.
3. Run ``pytest tests/conformance``. Anything the adapter gets wrong shows up as
   a failing contract item — which is the point, not a problem.

Everything the run needs comes in on the ``Ctx``; everything the contract checks
is asserted against the SAME ``Ctx``. That is what keeps assertions shared: a
driver that invents its own prompt text instead of using ``ctx.prompt_sentinel``
makes C4 unprovable for its framework, and C4 will say so.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..delivery import DEFAULT as DELIVERY_DEFAULT
from ..delivery import DELIVERY_MODES

# ── What a driver is handed ──────────────────────────────────────────────────


@dataclass(frozen=True)
class Ctx:
    """Everything a driver needs to run one phase. Nothing framework-specific.

    The sentinels are load-bearing. ``prompt_sentinel`` must appear in the text
    the model is asked, ``reply_sentinel`` must be what the stub model answers,
    and ``tool_name`` must be the tool the run calls. The contract asserts the
    wire carries those exact strings — which is how "the preview said
    ``system``" and "the preview was ``<object at 0x7f…>``" get caught without
    the contract knowing anything about the framework.
    """

    base_url: str
    api_key: str
    agent_name: str
    prompt_sentinel: str
    reply_sentinel: str
    tool_name: str
    tool_sentinel: str
    workdir: str
    skills: Tuple[Mapping[str, Any], ...] = ()
    lane: int = 0
    #: Which body channel this run is being held to — see ``delivery.py``.
    #: ``default`` (the per-driver matrix) means "whatever the adapter resolves
    #: to"; ``injected`` / ``tool_loaded`` mean the OTHER channel is switched off
    #: in this process's environment. A driver reads it for one reason only: to
    #: script its stub model against the tools that actually exist in this mode
    #: (asking for a ``load_skill`` tool the mode switched off would be a driver
    #: artifact dressed up as an adapter defect). It is never an assertion.
    delivery_mode: str = DELIVERY_DEFAULT

    def derive(self, lane: int, *, rename: bool = True) -> "Ctx":
        """A per-lane variant — distinct sentinels, and by default a distinct agent.

        Concurrency defects are cross-contamination defects, so every lane must
        be distinguishable on the wire. Derive, don't reuse.

        ``rename=False`` keeps the agent name: it is for phases run under
        PROCESS-WIDE instrumentation, where the framework only lets you name one
        agent, so per-lane names would be asking for something the API does not
        offer.
        """
        suffix = f"-lane{lane}"
        return Ctx(
            base_url=self.base_url,
            api_key=self.api_key,
            agent_name=self.agent_name + suffix if rename else self.agent_name,
            prompt_sentinel=self.prompt_sentinel + suffix,
            reply_sentinel=self.reply_sentinel + suffix,
            tool_name=self.tool_name,
            tool_sentinel=self.tool_sentinel + suffix,
            workdir=self.workdir,
            skills=self.skills,
            lane=lane,
            delivery_mode=self.delivery_mode,
        )


RunFn = Callable[[Ctx], Any]
FanoutFn = Callable[[Sequence[Ctx]], Any]


# ── the shared stub script ───────────────────────────────────────────────────


@dataclass(frozen=True)
class StubTurn:
    """One scripted model turn, framework-agnostic.

    Every framework's stub model answers the SAME script, so a contract item
    means the same thing everywhere: same tool call, same completion text, same
    token counts. A driver's stub only has to map these fields onto whatever
    message object its framework wants — which is the framework-specific part,
    and the only part.
    """

    #: ``(tool_name, args)`` when this turn asks for a tool, else None.
    tool_call: Optional[Tuple[str, Dict[str, Any]]]
    #: The assistant text for this turn (empty on a pure tool-call turn, which
    #: is what real providers do — and the case that shakes out preview bugs).
    content: str
    input_tokens: int
    output_tokens: int


def stub_script(ctx: Ctx, *, use_tool: bool = True) -> List[StubTurn]:
    """The turns a conformance stub model must produce, in order."""
    reply = StubTurn(None, ctx.reply_sentinel, 23, 7)
    if not use_tool:
        return [reply]
    return [
        StubTurn((ctx.tool_name, {"query": ctx.prompt_sentinel}), "", 17, 5),
        reply,
    ]


def tool_result(ctx: Ctx, query: str) -> str:
    """What every conformance stub tool returns."""
    return f"{ctx.tool_sentinel} for {query}"


def user_message(ctx: Ctx) -> str:
    """The user turn. Carries ``prompt_sentinel``, which C4 asserts on the wire."""
    return f"Please look up {ctx.prompt_sentinel} and report it."


#: The system prompt every driver uses. Static, so the auto-detected manifest
#: hash is stable across runs (which is what C7 grades).
SYSTEM_PROMPT = "You are a conformance fixture. Use the tool, then answer."

#: Model name every stub reports, so C3 reads the same field everywhere.
STUB_MODEL_NAME = "conformance-stub-1"


# ── the caller's side of a run (C15, C16) ────────────────────────────────────
#
# An adapter that hands its caller each run's trace (``on_trace``) is graded on
# what it hands over, and the only honest place to see that is the CALLER: what
# the observer was given, set beside what crossed the wire. So the observer is
# the suite's, never the driver's — a driver passes ``trace_observer(ctx)`` to
# its adapter exactly as a user passes their own, and what it records is sliced
# per phase by the harness and graded by ``contract.c15_invocation_observer``.

#: What :func:`trace_observer` raises once it has recorded the trace. On purpose:
#: an observer is the caller's code, and C15 holds every adapter to "an observer
#: that raises costs neither the run nor its trace".
OBSERVER_FAILURE = "conformance: the trace observer failed on purpose"

#: Written into the trace the observer was handed, AFTER it was recorded. If an
#: adapter handed over the trace it then exports instead of a copy, this text
#: reaches the wire, and C15 reads the wire for it.
OBSERVER_TAMPER = "conformance-observer-tamper"


class ObserverError(RuntimeError):
    """What the conformance observer raises — see :data:`OBSERVER_FAILURE`."""


_OBSERVED: List[Dict[str, Any]] = []
_OBSERVED_LOCK = threading.Lock()


def trace_observer(ctx: Ctx) -> Callable[[Any], None]:
    """The ``on_trace`` callable a driver hands its adapter in the ``nested`` phase.

    Records what it was handed — the argument's type and the trace as JSON —
    then edits the trace it holds and raises. Each of those three is a clause of
    C15: the argument shape, the hand-over is a detached copy, and a failing
    observer is isolated from the run and its export.
    """

    def _observe(trace: Any) -> None:
        cls = type(trace)
        try:
            dump = trace.model_dump(mode="json")
        except Exception:  # not a RunTrace at all — recorded, and C15 says so
            dump = {"id": str(getattr(trace, "id", trace))}
        entry = {
            "lane": ctx.lane,
            "type": f"{cls.__module__}.{cls.__qualname__}",
            "trace": dump,
        }
        with _OBSERVED_LOCK:
            _OBSERVED.append(entry)
        try:
            trace.user_input_preview = OBSERVER_TAMPER
            trace.skills_delivered.append(OBSERVER_TAMPER)
        except Exception:
            pass
        raise ObserverError(OBSERVER_FAILURE)

    return _observe


def observed_mark() -> int:
    """A cursor into everything the conformance observer has recorded."""
    with _OBSERVED_LOCK:
        return len(_OBSERVED)


def observed_since(mark: int) -> List[Dict[str, Any]]:
    """What the observer recorded after ``mark`` — one phase's slice."""
    with _OBSERVED_LOCK:
        return [dict(entry) for entry in _OBSERVED[mark:]]


# ── What a driver declares ───────────────────────────────────────────────────

#: Every capability flag, and the contract items it gates. Declared here so a
#: driver author sees the cost of turning a flag off: the items it silences.
CAPABILITY_ITEMS: Mapping[str, Tuple[str, ...]] = {
    # C17 rides has_tools: a framework with no tool loop has no tool call to
    # record, done or not.
    "has_tools": ("C5", "C17"),
    # C14 is gated by has_skills_rail and by rail_can_deliver_bodies, and by
    # nothing else. It must NOT appear under model_can_load_skill_bodies: an
    # adapter with no tool loop is exactly the one for which prompt injection is
    # the only body channel, so exempting it would exempt the case the item
    # exists to catch.
    # C18 and C19 grade routing, so a framework that is never routed has
    # nothing for either to read. They need no flag of their own: every rail
    # framework names its agents and holds conversations, and test_coverage
    # refuses a registered rail driver without the two hooks that run them.
    "has_skills_rail": ("C8", "C13", "C13b", "C14", "C18", "C19"),
    "supports_concurrency": ("C9",),
    "supports_error_path": ("C10", "C10b"),
    "failed_call_holds_its_input": ("C10b",),
    "supports_degenerate": ("C7b",),
    # Ordered AFTER has_skills_rail on purpose: na_reason() returns the FIRST
    # False flag that gates the item, so a framework with no rail at all keeps
    # printing its rail reason for C13b instead of needing a second one.
    "model_can_load_skill_bodies": ("C13b",),
    # Split out of model_can_load_skill_bodies (2026-08-29). That one flag was
    # answering two different questions — "can the MODEL pull a body?" (a true
    # statement about a tool loop, which C13b needs) and "can this rail get a
    # body in front of the model AT ALL?" — and the second answer is not a
    # capability, it is a defect. Same ordering rule: after has_skills_rail.
    # A driver may not actually set this False; see
    # test_coverage.test_no_rail_may_declare_it_cannot_deliver.
    "rail_can_deliver_bodies": ("C14",),
    # One flag, both items, because they are one hand-over: the observer gives
    # the caller the run's trace, and the parent link is what makes that trace
    # safe to count — the router stamps a delivery onto the caller's enclosing
    # trace too, and the platform credits it once only for a linked child. An
    # adapter that grows an observer is graded on the link the same day.
    # Not a judgement call per driver: test_coverage checks it against whether
    # the adapter's instrument() takes on_trace.
    "has_invocation_observer": ("C15", "C16"),
}


#: Where the SDK's adapters live, for a ``FrameworkLimit``'s static proof.
_SDK_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class FrameworkLimit:
    """A delivery mode a FRAMEWORK cannot do — declared with a CHECKED proof.

    ``Capabilities.__post_init__`` enforces only that a REASON EXISTS, never
    that it is true, and that gap is not theoretical: langchain's C13b N/A was
    argued in prose that was accurate, well written, and *was the defect* — "the
    model has no way to ASK for a body, so the strongest rung observable here is
    DELIVERED" describes a rail that then delivered nothing. Prose cannot tell a
    framework's limit from an adapter's choice, because both read identically.

    So a limit carries two things a reader cannot fake:

    * ``adapter_module`` + ``refusal_marker`` — the adapter must still SAY it, in
      source. Checked statically by
      ``test_coverage.test_every_framework_limit_is_still_in_the_adapter``.
    * the same marker must be EMITTED at runtime when the driver asks for the
      mode. ``contract.grade_delivery`` refuses the N/A without it, so a limit
      whose adapter quietly grew the capability stops being accepted rather than
      sitting in the matrix as a permanent excuse.

    ``adapter_module`` is relative to the repo root, e.g. ``decimalai/langchain.py``.
    """

    reason: str
    adapter_module: str
    refusal_marker: str

    @property
    def adapter_path(self) -> Path:
        return _SDK_ROOT / self.adapter_module

    def marker_in_source(self) -> bool:
        """Whether the adapter still contains the refusal this limit cites."""
        try:
            return self.refusal_marker in self.adapter_path.read_text()
        except OSError:
            return False


@dataclass(frozen=True)
class Capabilities:
    """Which contract items apply to this framework.

    A False flag is a claim that the framework *genuinely cannot* do the thing —
    not that the driver author did not get round to it. Every False flag needs a
    ``reasons`` entry, enforced at construction, and that reason is printed in
    the conformance matrix next to the N/A. Nothing is ever silently skipped.
    """

    # Every flag defaults True on purpose: the default position is "this
    # framework is held to the whole contract", and dropping an item is an
    # explicit, reasoned act rather than something you get by not typing it.
    has_tools: bool = True
    has_skills_rail: bool = True
    #: Whether the MODEL can ask this adapter for a skill body mid-turn (the
    #: native ``load_skill`` tool). False on a prompt-injection-only rail, where
    #: the strongest observable rung is *delivered* and there is no model action
    #: for C13b to find. It does NOT silence C13: forbidding a fabricated
    #: activation applies to every rail, and a rail with no loader is exactly
    #: where a delivered body is most likely to be promoted to an activation.
    model_can_load_skill_bodies: bool = True
    #: Whether this rail can get a body in front of the model by ANY channel.
    #: There is no legitimate False here while ``has_skills_rail`` is True — a
    #: rail that cannot deliver is not a rail, it is the defect C14 exists to
    #: catch — and ``test_coverage.test_no_rail_may_declare_it_cannot_deliver``
    #: refuses that combination. It is a named flag rather than nothing at all
    #: so that "declare C14 N/A" is a move somebody has to make explicitly, in a
    #: place a guard is watching, instead of by widening
    #: ``model_can_load_skill_bodies`` until it covers C14 too.
    rail_can_deliver_bodies: bool = True
    supports_concurrency: bool = True
    supports_error_path: bool = True
    #: Whether what the framework records of a model call that FAILED still says what the
    #: model was asked. False: nothing an adapter gets to see holds the run's question.
    failed_call_holds_its_input: bool = True
    supports_degenerate: bool = True
    #: Whether the adapter hands its caller each run's trace — an ``on_trace``
    #: observer on its ``instrument()`` — and so owes C15 (the observer's
    #: contract) and C16 (that trace is filed under the caller's enclosing
    #: ``decimalai.start_trace()``). False is not this suite's opinion:
    #: ``test_coverage.test_observer_declarations_match_the_adapter_signatures``
    #: reads it off the adapter's own signature.
    has_invocation_observer: bool = True
    reasons: Mapping[str, str] = field(default_factory=dict)
    #: delivery mode -> the FrameworkLimit that makes it structurally
    #: impossible here. Empty for a framework that can do both channels.
    delivery_limits: Mapping[str, FrameworkLimit] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for flag in CAPABILITY_ITEMS:
            if not getattr(self, flag) and not self.reasons.get(flag):
                raise ValueError(
                    f"Capabilities.{flag}=False needs reasons[{flag!r}] — an item a "
                    f"framework cannot do is declared N/A once, with a reason that "
                    f"gets printed. Silent skips are the failure mode this suite exists "
                    f"to remove."
                )
        for mode, limit in self.delivery_limits.items():
            if mode not in DELIVERY_MODES:
                raise ValueError(
                    f"delivery_limits names {mode!r}, which is not a delivery mode "
                    f"({', '.join(DELIVERY_MODES)}) — a limit on a mode that does not "
                    f"exist silences nothing and reads like coverage."
                )
            if not isinstance(limit, FrameworkLimit):
                raise ValueError(
                    f"delivery_limits[{mode!r}] must be a FrameworkLimit carrying a "
                    f"checkable proof, not {type(limit).__name__}. A reason in prose "
                    f"is how C13b was N/A'd on langchain by a sentence that WAS the "
                    f"defect."
                )

    def na_reason(self, item: str) -> Optional[str]:
        """Why ``item`` does not apply here, or None if it does apply."""
        for flag, items in CAPABILITY_ITEMS.items():
            if item in items and not getattr(self, flag):
                return self.reasons[flag]
        return None

    def delivery_limit(self, mode: str) -> Optional[FrameworkLimit]:
        """The framework limit making ``mode`` impossible here, or None.

        A framework with no rail at all has no delivery cell to grade, and says
        so through ``has_skills_rail`` — not through a limit per mode.
        """
        if not self.has_skills_rail:
            return None
        return self.delivery_limits.get(mode)


@dataclass(frozen=True)
class Shape:
    """A SECOND documented way to install, build or start a run of this framework.

    The phases above run each framework's main documented snippet. A framework
    usually documents more than one way in — ADK's ``Runner(app=App(...))``
    beside ``Runner(agent=...)``, OpenAI Agents' ``SandboxAgent`` beside
    ``Agent``, ``messages.stream()`` beside ``messages.create()``, the init flag
    followed by ``instrument()`` — and every one of those was found broken in
    the 2026-10-13 integration audit while the main snippet was green: a crash
    at construction, zero router calls, every run sent twice.

    So a driver names the second shapes it knows about, and each runs as its own
    phase (``shape:<name>``) graded by ``contract.grade_shape`` (the S1 axis)
    against the run contract: it constructs and runs, each run ships exactly one
    accepted trace under the agent asked for, and a ``routed`` shape is routed
    like the main snippet is. The phases are ordinary phases too, so C2, C6,
    C11, C12, C17 and C18 read them as well.

    ``run`` is handed ``lanes`` contexts, one per run, each with its own agent
    name and sentinels. Like every hook, it holds no assertions.
    """

    #: Short id, used in the phase name, the test id and the matrix.
    name: str
    #: What the shape is and where the SDK or the docs give it. Printed with
    #: the result, so a red cell says what was being run.
    doc: str
    #: Runs the shape once per lane.
    run: FanoutFn
    #: How many runs the shape makes. Each must ship exactly one trace.
    lanes: int = 1
    #: Whether the shape runs with the skills rail on, and so must be routed:
    #: a routing call made for each run, its routing_id on that run's trace, the
    #: offered menu in front of the model.
    routed: bool = False
    #: Whether the run's tool fails in a way of the framework's own that raises nothing:
    #: the model is told, and answers. The step and the call must then read as failed.
    tool_fails: bool = False


@dataclass(frozen=True)
class Driver:
    """One framework's way of running its documented snippet. No assertions."""

    #: Short id, used in test ids and the matrix.
    name: str
    #: Docs capability-table slugs this driver covers (see the coverage guard).
    covers: frozenset
    #: Importable module names the driver needs. Missing → driver unavailable.
    requires: Tuple[str, ...]
    #: The SDK entry point exercised, for the report (e.g. "decimalai.langchain.CallbackHandler").
    entrypoint: str
    #: Executes the documented snippet once. Return value is ignored by the contract.
    run: RunFn
    capabilities: Capabilities = field(default_factory=Capabilities)
    #: N lanes at once, natively (threads, asyncio, whatever the framework does).
    run_concurrent: Optional[FanoutFn] = None
    #: A run that fails partway through.
    run_error: Optional[RunFn] = None
    #: A run with no model and no tools — the manifest-gate case.
    run_degenerate: Optional[RunFn] = None
    #: The skills rail, one run per lane, as concurrently as the framework
    #: allows. Takes a lane list (like ``run_concurrent``) so routing-id leakage
    #: between runs is visible. Runs LAST, because on several adapters enabling
    #: the rail is an irreversible process-wide monkey-patch.
    run_skills: Optional[FanoutFn] = None
    #: The documented snippet once more, with ``trace_observer(ctx)`` handed to
    #: the adapter as its ``on_trace``. The HARNESS runs it inside a
    #: ``decimalai.start_trace()`` it opens itself — the caller's enclosing
    #: trace — so the driver neither opens nor sees it.
    run_nested: Optional[RunFn] = None
    #: The skills rail on an agent the FRAMEWORK does not name the way DecimalAI
    #: does — unnamed where the framework allows it, named something else where
    #: it requires a name — with the DecimalAI agent named once, where the
    #: adapter documents taking it. Handed a ctx whose agent name differs from
    #: every other phase's. C18 grades that the agent the run was ROUTED for is
    #: the agent its trace is FILED under; C6 grades that it is the one asked for.
    run_unnamed: Optional[RunFn] = None
    #: Two turns of ONE conversation with the skills rail on: ``ctxs[0]`` is the
    #: first turn, ``ctxs[1]`` the second, which carries the first turn's history
    #: in whatever form the framework documents (``message_history=``, the
    #: previous result's input list, the same session, the message list). The
    #: second turn's prompt sentinel CONTAINS the first's, so a stub keyed on the
    #: longest sentinel answers each turn as itself. C19 grades both turns routed.
    run_conversation: Optional[FanoutFn] = None
    #: What names the conversation in ``run_conversation`` (LangGraph's ``thread_id``,
    #: ADK's session, ``agent_config().conversation()``), where the framework has such
    #: a thing. C19 then also grades that both turns are filed under one session.
    conversation_named_by: Optional[str] = None
    #: Second documented shapes, each its own phase — see ``Shape``.
    shapes: Tuple[Shape, ...] = ()
    #: The documented snippet loads its agent FROM DecimalAI (``agent_config(name)``),
    #: which fails fast on an agent the workspace does not hold. So, as for a user
    #: who created the agent in the dashboard, each phase's agent exists there
    #: first: the harness registers it on the probe with ``SYSTEM_PROMPT`` saved.
    loads_agent_from_platform: bool = False
    #: The framework distributions whose SDK floor gates this driver: one
    #: installed below the floor ``pyproject.toml`` declares makes the driver
    #: unavailable, with the reason (see ``floors.py``). Name the framework
    #: itself, never a provider SDK such as ``openai``, whose floor belongs to
    #: one test environment and not the other.
    frameworks: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """A claimed capability must come with the hook that exercises it.

        Without this, ``supports_error_path=True`` and no ``run_error`` fails C10
        with "a failing run produced 0 traces" — a true statement about a phase
        that never ran, which sends the reader hunting an adapter bug that is
        really a driver omission. Fail at construction with the real reason.
        """
        # `run_unnamed` / `run_conversation` are not required HERE, though a rail
        # needs both: C18 and C19 already fail by name when their phase did not
        # run, so the misdirection this guard exists to prevent cannot happen,
        # and a Driver built ad hoc (a unit test's stand-in) need not grow hooks
        # it never runs. `test_coverage.test_every_rail_driver_runs_the_unnamed_
        # and_conversation_shapes` requires them of every REGISTERED driver.
        required = {
            "has_skills_rail": ("run_skills",),
            "supports_concurrency": ("run_concurrent",),
            "supports_error_path": ("run_error",),
            "supports_degenerate": ("run_degenerate",),
            "has_invocation_observer": ("run_nested",),
        }
        for flag, hooks in required.items():
            for hook in hooks:
                if getattr(self.capabilities, flag) and getattr(self, hook) is None:
                    raise ValueError(
                        f"driver {self.name!r} declares {flag}=True but has no "
                        f"{hook}(). Either implement the hook or set {flag}=False "
                        f"with a reason."
                    )
        names = [s.name for s in self.shapes]
        if len(set(names)) != len(names):
            raise ValueError(
                f"driver {self.name!r} declares shapes with duplicate names: {names}"
            )
        for shape in self.shapes:
            if not isinstance(shape, Shape) or shape.lanes < 1 or not shape.doc.strip():
                raise ValueError(
                    f"driver {self.name!r}: shape {getattr(shape, 'name', shape)!r} must "
                    f"be a Shape with at least one lane and a doc saying what it runs"
                )
            if shape.routed and not self.capabilities.has_skills_rail:
                raise ValueError(
                    f"driver {self.name!r}: shape {shape.name!r} is routed=True on a "
                    f"driver with no skills rail — there is nothing to route"
                )

    @property
    def below_floor(self) -> List[str]:
        """Why each of this driver's frameworks is too old to grade, if any is."""
        from ..floors import below_floor

        return [why for dist in self.frameworks if (why := below_floor(dist))]

    @property
    def available(self) -> bool:
        return all(_importable(m) for m in self.requires) and not self.below_floor

    @property
    def missing_requirements(self) -> List[str]:
        """What stops this driver running: an import that does not resolve, or a
        framework installed below the SDK's floor."""
        return [m for m in self.requires if not _importable(m)] + self.below_floor


def _importable(module: str) -> bool:
    """Whether ``module`` can be found, without importing it.

    ``find_spec`` RAISES rather than returning None when a dotted name's
    PARENT is absent — so a driver requiring
    ``openinference.instrumentation.openai`` in a checkout that has no
    ``openinference`` at all would crash driver DISCOVERY, taking the whole
    conformance suite down with it instead of marking one driver unavailable.
    Several drivers declare dotted requirements (``google.adk``,
    ``opentelemetry.sdk``, both openinference instrumentors), so this is the
    ordinary case, not an edge one.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def fanout_threads(run: RunFn) -> FanoutFn:
    """Run one lane per OS thread. The default for anything not natively async.

    Here so a driver gets concurrency for free:
    ``run_concurrent=fanout_threads(run)``.
    """

    def _run(ctxs: Sequence[Ctx]) -> List[Any]:
        with ThreadPoolExecutor(max_workers=max(1, len(ctxs))) as pool:
            return list(pool.map(run, list(ctxs)))

    return _run


class DriverError(RuntimeError):
    """Raised by ``run_error`` drivers to make a run fail on purpose."""


# ── Registry ─────────────────────────────────────────────────────────────────

#: Every driver module under ``tests/conformance/drivers/``.
DRIVER_MODULES: Tuple[str, ...] = (
    "langchain",
    "openai_agents",
    "llamaindex",
    "adk",
    "crewai",
    "generic_otel",
    "claude_agent_sdk",
    # Last on purpose: this one enables the OpenInference Anthropic
    # instrumentor, which is a process-wide singleton — running it before the
    # other OTel-routed drivers would bind its tracer to their pipeline.
    "anthropic",
    # Last for the same reason, one SDK over: Pydantic AI does no tracing of
    # its own, so its documented setup pairs it with `init(openai=True)` —
    # which turns on the OpenInference instrumentor for the `openai` SDK
    # process-wide and irreversibly. Run before `openai_agents` it would
    # capture every OpenAI Agents run a SECOND time, as one extra trace per
    # LLM call, and grade that driver on traffic its adapter never sent.
    "pydantic_ai",
    # The raw OpenAI SDK turns on that same instrumentor (init(openai=True), and
    # decimalai.openai.agent_config() for its runs), so it goes last too.
    "openai_sdk",
    # The Gemini API turns on OpenInference's google-genai instrumentor, process-wide.
    "google_genai",
)

#: The frameworks the product ADVERTISES, as slugs derived from the capability
#: table in https://docs.decimal.ai/sdk/python/frameworks. Vendored here so the
#: coverage guard still bites in a checkout that has only this repo;
#: ``test_advertised_snapshot_matches_docs`` re-derives it whenever the docs repo
#: IS on disk, so the snapshot cannot quietly go stale.
#:
#: There is deliberately no companion "known missing" ledger. An earlier draft
#: had one, and a ledger that suppresses the coverage failure turns the guard
#: into a formality — add the docs row, add the ledger line, stay green. A
#: framework that genuinely cannot satisfy part of the contract declares those
#: ITEMS N/A in its driver's ``Capabilities``, with a printed reason; it never
#: opts out of having a driver. See ``tests/conformance/test_coverage.py``.
ADVERTISED_SNAPSHOT: frozenset = frozenset({
    "langchain", "langgraph",
    "openai-agents",
    "claude-agent-sdk", "claude-code",
    "pydantic-ai",
    "google-adk",
    # The capability table's Anthropic Messages API row, new with
    # decimalai.anthropic.agent_config() (0.23).
    "anthropic-messages-api",
    # The OpenAI SDK row, new with decimalai.openai.agent_config() (0.25).
    "openai-sdk",
    # The Gemini API row, new with decimalai.google_genai.agent_config() (0.25).
    "gemini-api",
    "llamaindex",
    "crewai",
    "generic-otel",
})


def all_drivers() -> List[Driver]:
    drivers: List[Driver] = []
    for mod_name in DRIVER_MODULES:
        mod = importlib.import_module(f"{__name__}.{mod_name}")
        driver = getattr(mod, "DRIVER", None)
        if not isinstance(driver, Driver):
            raise RuntimeError(
                f"tests/conformance/drivers/{mod_name}.py must define a module-level "
                f"DRIVER = Driver(...)"
            )
        drivers.append(driver)
    return drivers
