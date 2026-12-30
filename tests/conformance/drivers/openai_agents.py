"""OpenAI Agents SDK driver.

Runs the snippet documented at ``https://docs.decimal.ai/sdk/python/frameworks/openai-agents``
— build an ``agents.Agent``, hand it to ``instrument(agent=...)`` for full
introspection, then ``Runner.run_sync`` — plus, for the skills rail, the
``agent_config(name)`` form: the agent's prompt and skills pulled from DecimalAI
and plugged into the developer's own ``Agent(instructions=..., tools=[...])``.
That is where semantic routing engages: the config's instructions function
reads the turn's user message off ``RunContextWrapper.turn_input`` and routes on
it. Since 0.18 nothing patches the SDK, so the rail is on only for the agents
built that way (``Driver.loads_agent_from_platform``: the harness puts each
phase's agent in the workspace first, as the dashboard would).

The model is a stub, but the model *path* is real: ``OpenAIResponsesModel``
against :mod:`._openai_wire`. That is the API a plain ``Agent(model="gpt-…")``
uses, so the run produces the ``response`` spans ``_handle_response`` owns
capture from — the code most users' traces actually go through. A hand-written
``Model`` subclass would emit no span at all and grade nothing.

Two deliberate choices, both documented forms of the same entry point:

* ``exclusive=True`` (the adapter's "Custom path"). It replaces the SDK's
  default processors instead of adding alongside them, which keeps the tier
  hermetic — the stock exporter would otherwise try to ship every phase to
  OpenAI's own trace backend — and keeps re-installing per phase from stacking
  processors, which would double-count every trace and fail C9/C10 on a driver
  artifact rather than an adapter defect.
* One ``agent_config()`` per agent name in a phase, shared by its lanes: the
  documented module-level config that every run of that agent goes through.

``disk_sync`` is left at its default on purpose. It is what a user who follows
the docs gets, and whatever it writes into the working directory is exactly
what C11 exists to grade. The one exception is the skills phase's seeding call
(see ``run_skills``).

NO ASSERTIONS BELOW THIS LINE. That is the driver contract.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Sequence

from ..delivery import INJECTED
from . import (
    STUB_MODEL_NAME,
    SYSTEM_PROMPT,
    Capabilities,
    Ctx,
    Driver,
    Shape,
    StubTurn,
    fanout_threads,
    stub_script,
    tool_result,
    trace_observer,
    user_message,
)
from ._openai_wire import OpenAIWire

# One stub-model server for the whole module: it is stateless (the answer is
# derived from the request), so every phase and every lane can share it.
_WIRE: Optional[OpenAIWire] = None


def _wire() -> OpenAIWire:
    global _WIRE
    if _WIRE is None:
        _WIRE = OpenAIWire().start()
    return _WIRE


# ── the documented snippet's pieces ──────────────────────────────────────────


def _model() -> Any:
    """The default model class, pointed at the stub server."""
    from agents import OpenAIResponsesModel

    return OpenAIResponsesModel(
        model=STUB_MODEL_NAME, openai_client=_wire().async_client()
    )


def _tool(ctx: Ctx, **settings: Any) -> Any:
    from agents import function_tool

    async def lookup(query: str) -> str:
        """Look a value up for the conformance run."""
        if "timeout" in settings:
            await asyncio.sleep(5)
        return tool_result(ctx, query)

    return function_tool(lookup, name_override=ctx.tool_name, **settings)


def _agent(
    ctx: Ctx, *, tools: bool = True, guardrails: Sequence[Any] = (), name: Optional[str] = None,
) -> Any:
    from agents import Agent

    return Agent(
        name=name or ctx.agent_name,
        instructions=SYSTEM_PROMPT,
        tools=[_tool(ctx)] if tools else [],
        model=_model(),
        input_guardrails=list(guardrails),
    )


def _skills_agent(
    ctx: Ctx, *, name: Optional[str] = None, cls: Any = None,
    configs: Optional[Dict[str, Any]] = None,
) -> Any:
    """The documented ``agent_config()`` snippet: this agent's prompt and skills
    from DecimalAI, plugged into the developer's own ``Agent``. ``configs``
    shares one config per agent name, as a module-level one would be."""
    from agents import Agent

    from decimalai.openai_agents import agent_config

    configs = {} if configs is None else configs
    if ctx.agent_name not in configs:
        configs[ctx.agent_name] = agent_config(ctx.agent_name)
    support = configs[ctx.agent_name]
    return (cls or Agent)(
        name=name or support.name,
        instructions=support.instructions,
        tools=[_tool(ctx), *support.tools],
        model=_model(),
    )


def _skill_script(ctx: Ctx) -> List[StubTurn]:
    """The rail's script: call ``load_skill``, then answer.

    ``load_skill`` is the rail this framework advertises, and it is a real tool
    in a real tool loop here — the body comes back mid-run. Same shape and same
    reply text as the shared script; only the tool called differs, because the
    tool IS the mechanism under test.

    In the ``injected`` delivery cell the ``load_skill`` tool is switched OFF in
    this process's environment (``DECIMALAI_LOAD_SKILL_TOOL=0``), so the model is
    scripted onto the ordinary conformance tool instead: asking for a tool that
    does not exist would be a driver artifact dressed up as an adapter defect.
    The body has to arrive by injection in that cell, which is the point of it.
    """
    turns = stub_script(ctx)
    if not ctx.skills or ctx.delivery_mode == INJECTED:
        return turns
    ask, answer = turns[0], turns[-1]
    return [
        StubTurn(
            tool_call=("load_skill", {"name": ctx.skills[0]["name"]}),
            content=ask.content,
            input_tokens=ask.input_tokens,
            output_tokens=ask.output_tokens,
        ),
        answer,
    ]


# ── phases ───────────────────────────────────────────────────────────────────


def run(ctx: Ctx) -> Any:
    """The documented snippet: introspected install, then a run."""
    from agents import Runner

    from decimalai.openai_agents import instrument

    _wire().register(ctx)
    agent = _agent(ctx)
    instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True)
    return Runner.run_sync(agent, user_message(ctx))


def run_nested(ctx: Ctx) -> Any:
    """The same snippet, with the suite's observer given to ``instrument()``."""
    from agents import Runner

    import decimalai.openai_agents as oa

    _wire().register(ctx)
    agent = _agent(ctx)
    oa.instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True, on_trace=trace_observer(ctx))
    try:
        return Runner.run_sync(agent, user_message(ctx))
    finally:
        oa._tracing_processor.on_trace = None


def run_error(ctx: Ctx) -> Any:
    """The same snippet, with the model failing the request."""
    from agents import Runner

    from decimalai.openai_agents import instrument

    _wire().register(ctx, fail=True)
    agent = _agent(ctx)
    instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True)
    return Runner.run_sync(agent, user_message(ctx))


def run_degenerate(ctx: Ctx) -> Any:
    """A run that trips an input guardrail before the first model call.

    This is the manifest-gate case for this framework, and the exact one the
    adapter's ``_adopt_existing_manifest`` was written for: no model call, no
    tool call, nothing structural observed. The agent declares no tools either,
    so a run graded on its own slice would look like "all tools removed".
    """
    from agents import GuardrailFunctionOutput, Runner, input_guardrail

    from decimalai.openai_agents import instrument

    @input_guardrail
    async def stop_before_the_model(ctx_wrapper: Any, agent: Any, data: Any) -> Any:
        return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

    _wire().register(ctx)
    agent = _agent(ctx, tools=False, guardrails=[stop_before_the_model])
    instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True)
    return Runner.run_sync(agent, user_message(ctx))


def run_concurrent(ctxs: Sequence[Ctx]) -> Any:
    """N lanes at once, each its own agent.

    Every install happens BEFORE any lane starts. ``exclusive=True`` swaps the
    processor list, and swapping it out from under a trace already in flight
    would lose that trace — a driver artifact that would read as an adapter
    isolation bug.
    """
    from agents import Runner

    from decimalai.openai_agents import instrument

    agents = []
    for ctx in ctxs:
        _wire().register(ctx)
        agent = _agent(ctx)
        instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True)
        agents.append(agent)

    def _one(pair: Any) -> Any:
        ctx, agent = pair
        return Runner.run_sync(agent, user_message(ctx))

    return fanout_threads(_one)(list(zip(ctxs, agents)))


def run_skills(ctxs: Sequence[Ctx]) -> Any:
    """The skills rail: ``agent_config()`` agents, N lanes at once.

    The lanes share one agent name and so one config, the way every run of a
    module-level agent does. Each lane asks a different question, so the router
    mints a routing decision per lane and a leaked one is visible.
    """
    from agents import Runner

    from decimalai.openai_agents import instrument

    # `skills=` seeds the adapter's own skills registry, which is what makes the
    # INFERRED rung path (`_infer_skill_rungs`) run at all — it returns early on an
    # empty registry. Until 2026-09-05 every driver left it empty, so C13 ("nothing is
    # recorded as activated that the model did not ask for") passed on all nine
    # drivers by never seeing a candidate: its own message said "recorded no
    # activation" every time. Measured that day by folding delivered names into
    # `skills_loaded_by_agent` inside the adapter — the exact fabrication C13 forbids —
    # and watching the whole matrix stay green, 155 passed.
    #
    # ⚠ SEEDING IS NECESSARY AND NOT SUFFICIENT, and an audit on the same day caught this
    # comment claiming otherwise. With the registry seeded the path RUNS — 24 times in a
    # full matrix — but it returns `offered=[] delivered=[]` every time, because
    # `infer_prompt_rungs` suppresses names the router already accounted for and every rail
    # here has the router reporting. So the matrix still does not grade that fabrication.
    # What grades it is `tests/test_inference_never_writes_the_activation_rung.py`, which
    # makes the router silent; two of its cases go red under the fold. Seeding is worth
    # keeping because an unreachable line is a worse kind of green than an unexercised one.
    #
    # `disk_sync=False`: this call only seeds that registry. The documented skills
    # path, `init(openai_agents=True)` then `agent_config()`, reads no local SKILL.md
    # (the skills come from DecimalAI), and a direct instrument() given skills would
    # upload them and write `.decimal/install.json`, which is not what a user gets.
    instrument(
        agent_name=ctxs[0].agent_name,
        exclusive=True,
        skills=[dict(sk) for ctx in ctxs for sk in ctx.skills],
        disk_sync=False,
    )

    configs: Dict[str, Any] = {}
    pairs = []
    for ctx in ctxs:
        _wire().register(ctx, script=_skill_script(ctx))
        pairs.append((ctx, _skills_agent(ctx, configs=configs)))

    def _one(pair: Any) -> Any:
        ctx, agent = pair
        return Runner.run_sync(agent, user_message(ctx))

    return fanout_threads(_one)(pairs)


#: What the unnamed phase's Agent calls itself: anything but the DecimalAI name.
_FRAMEWORK_AGENT_NAME = "Assistant"


def run_unnamed(ctx: Ctx) -> Any:
    """The rail on an Agent OpenAI Agents names one way and DecimalAI another.

    An OpenAI Agents ``Agent`` cannot be unnamed — ``name`` is required — so
    the case is the one ADK's driver grades: the framework object is called
    ``Assistant`` while the DecimalAI agent, named once in ``agent_config()``, is
    this run's. The trace and the routing call must both name the DecimalAI
    agent. A run with no DecimalAI name at all is a unit test instead
    (tests/test_init_agent_name_defaults.py).
    """
    from agents import Runner

    _wire().register(ctx, script=_skill_script(ctx))
    return Runner.run_sync(_skills_agent(ctx, name=_FRAMEWORK_AGENT_NAME), user_message(ctx))


def run_conversation(ctxs: Sequence[Ctx]) -> Any:
    """Two turns: the second run's input is the first's ``to_input_list()`` plus
    a new user message — the SDK's documented manual conversation pattern, with the
    ``group_id`` it documents for linking the runs of one chat."""
    from agents import RunConfig, Runner

    first, second = ctxs
    for ctx in ctxs:
        _wire().register(ctx, script=_skill_script(ctx))
    agent = _skills_agent(first)
    one_chat = RunConfig(group_id=f"conformance-{first.agent_name}")
    turn_one = Runner.run_sync(agent, user_message(first), run_config=one_chat)
    history = turn_one.to_input_list() + [
        {"role": "user", "content": user_message(second)}
    ]
    return Runner.run_sync(agent, history, run_config=one_chat)


def _sandbox_shape(ctxs: Sequence[Ctx]) -> Any:
    """A ``SandboxAgent`` built from ``agent_config()``, run in a local sandbox session.

    ``agents.sandbox.SandboxAgent`` is a ``@dataclass`` subclass of ``Agent``
    with its own generated ``__init__``, and a sandbox run executes a CLONE of
    it whose ``instructions`` is the sandbox's own prompt builder around ours.
    The run is the SDK's documented local form: ``RunConfig(sandbox=
    SandboxRunConfig(client=UnixLocalSandboxClient()))``. The model only calls
    the conformance tool, so no sandbox command ever runs.
    """
    from agents import RunConfig, Runner
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

    out = []
    for ctx in ctxs:
        _wire().register(ctx)
        agent = _skills_agent(ctx, cls=SandboxAgent)
        out.append(Runner.run_sync(
            agent, user_message(ctx),
            run_config=RunConfig(sandbox=SandboxRunConfig(client=UnixLocalSandboxClient())),
        ))
    return out


def _init_flag_shape(ctxs: Sequence[Ctx]) -> Any:
    """``decimalai.init(openai_agents=True)``, then ``agent_config()``.

    The documented one-liner, then the documented way to give an agent its
    prompt and skills: two registrations of one processor if either call
    stacked a second. Neither is exclusive, which is how a user makes them; the
    stock OpenAI exporter is already off in this process (every earlier phase
    installed exclusively), so nothing leaves 127.0.0.1.
    """
    from agents import Runner

    import decimalai

    out = []
    for ctx in ctxs:
        _wire().register(ctx)
        decimalai.init(
            api_key=ctx.api_key, base_url=ctx.base_url, verify=False,
            openai_agents=True, agent_name=ctx.agent_name,
        )
        out.append(Runner.run_sync(_skills_agent(ctx), user_message(ctx)))
    return out


def _tool_out_of_time(ctxs: Sequence[Ctx]) -> Any:
    """``function_tool(timeout=...)``: the SDK tells the model that the time ran out, and marks no span."""
    from agents import Runner

    from decimalai.openai_agents import instrument

    out = []
    for ctx in ctxs:
        _wire().register(ctx)
        agent = _agent(ctx, tools=False)
        agent.tools = [_tool(ctx, timeout=0.01)]
        instrument(agent=agent, agent_name=ctx.agent_name, exclusive=True)
        out.append(Runner.run_sync(agent, user_message(ctx)))
    return out


DRIVER = Driver(
    name="openai-agents",
    covers=frozenset({"openai-agents"}),
    requires=("agents", "openai"),
    frameworks=("openai-agents",),
    entrypoint="decimalai.openai_agents.instrument(agent=...) / agent_config(name)",
    run=run,
    run_concurrent=run_concurrent,
    run_error=run_error,
    run_degenerate=run_degenerate,
    run_nested=run_nested,
    run_skills=run_skills,
    run_unnamed=run_unnamed,
    run_conversation=run_conversation,
    conversation_named_by="RunConfig(group_id=...)",
    loads_agent_from_platform=True,
    shapes=(
        Shape(
            name="sandbox_agent",
            doc=(
                "agents.sandbox.SandboxAgent built from agent_config(name)'s "
                "instructions and tools, run with RunConfig(sandbox=SandboxRunConfig("
                "client=UnixLocalSandboxClient()))"
            ),
            run=_sandbox_shape,
            routed=True,
        ),
        Shape(
            name="init_flag_then_load_agent",
            doc=(
                "decimalai.init(openai_agents=True, agent_name=...) followed by "
                "agent_config(name) into the Agent, then Runner.run_sync"
            ),
            run=_init_flag_shape,
            routed=True,
        ),
        Shape(
            name="tool_out_of_time",
            doc="a function_tool(timeout=...) that takes longer",
            run=_tool_out_of_time,
            tool_fails=True,
        ),
    ),
    capabilities=Capabilities(
        has_tools=True,
        has_skills_rail=True,
        supports_concurrency=True,
        supports_error_path=True,
        supports_degenerate=True,
        failed_call_holds_its_input=False,
        reasons={
            "failed_call_holds_its_input": (
                "OpenAIResponsesModel puts a request's input on its span once the answer is "
                "there, so when the first call fails no span holds the question. A run of "
                "agent_config() says it all the same: it reads the run's message before the "
                "model is asked. test_openai_agents_ask_others checks both halves."
            ),
        },
    ),
)
