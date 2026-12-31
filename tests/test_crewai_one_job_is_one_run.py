"""However a program starts a CrewAI job, DecimalAI stores one run of it, and the same one.

The OpenInference instrumentor opens a job's steps around the sync methods alone. Up to 0.32
``Crew.akickoff()`` and ``Agent.akickoff()`` stored a run per model call, with no crew or agent in
it, and ``Crew(stream=True)`` stored the job plus an empty run whose answer was a Python object's name.

Real CrewAI under the real instrumentor. Only the model is scripted, and it leaves the span the
OpenAI instrumentor leaves for a call.
"""

from __future__ import annotations

import asyncio
from typing import Any, List

import pytest

import tests.test_crewai_trace_observer_and_parent as harness

if not harness.HAS_REAL_CREWAI:
    pytest.skip("needs CrewAI and its instrumentor", allow_module_level=True)

from crewai import Agent, Crew, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402

from decimalai.schema.common import Status  # noqa: E402

_reset_sdk = harness._reset_sdk
QUESTION, ANSWER = "What fee applies to an opened box?", "23.5%"


@pytest.fixture
def pipe():
    from openinference.instrumentation.crewai import CrewAIInstrumentor

    import decimalai.crewai as dc

    instrumentor = CrewAIInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:  # pragma: no cover
        pytest.skip("CrewAI is already instrumented in this process")
    pipeline = harness._Pipeline(batched=True)
    instrumentor.instrument(tracer_provider=pipeline.provider)
    dc._tracer_providers.clear()
    dc._wire_tracer_provider(pipeline.provider)  # after the instrumentor, as init(crewai=True) does it
    yield pipeline
    instrumentor.uninstrument()


class _ScriptedLLM(BaseLLM):
    tracer: Any = None
    fails: bool = False

    def call(self, messages, *_: Any, **__: Any):
        with self.tracer.start_as_current_span("ChatCompletion", attributes={
                "openinference.span.kind": "LLM", "llm.model_name": "gpt-5.4-mini"}):
            if self.fails:
                raise RuntimeError("the model failed")
            return f"Thought: I know it\nFinal Answer: {ANSWER}"

    async def acall(self, messages, *_: Any, **__: Any):
        await asyncio.sleep(0)
        return self.call(messages)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return 8192


def _agent(pipe: Any, role: str = "Support", fails: bool = False) -> Agent:
    return Agent(role=role, goal="Resolve the ticket", backstory="You are terse.", max_retry_limit=0,
                 llm=_ScriptedLLM(model="scripted-stub", tracer=pipe.other, fails=fails))


def _crew(pipe: Any, fails: bool = False, **more: Any) -> Crew:
    agents = [_agent(pipe, "Support", fails), _agent(pipe, "Checker", fails)]
    return Crew(name="Desk", agents=agents, tasks=[
        Task(description="What fee applies to {what}?", expected_output="the fee", agent=agent)
        for agent in agents], **more)


ABOUT = {"what": "an opened box"}


def _read(stream: Any) -> str:
    for _ in stream:
        pass
    return stream.result.raw


async def _aread(stream: Any) -> str:
    async for _ in stream:
        pass
    return stream.result.raw


async def _in_a_loop(pipe: Any, fails: bool) -> str:
    return (await _agent(pipe, fails=fails).kickoff(QUESTION)).raw


async def _astream(crew: Crew, how: str) -> str:
    return await _aread(await getattr(crew, how)(inputs=ABOUT))


CREWS = {
    "kickoff": lambda pipe, fails=False: _crew(pipe, fails).kickoff(inputs=ABOUT).raw,
    "kickoff_async": lambda pipe, fails=False: asyncio.run(_crew(pipe, fails).kickoff_async(inputs=ABOUT)).raw,
    "akickoff": lambda pipe, fails=False: asyncio.run(_crew(pipe, fails).akickoff(inputs=ABOUT)).raw,
    "kickoff, streamed": lambda pipe, fails=False: _read(_crew(pipe, fails, stream=True).kickoff(inputs=ABOUT)),
    "kickoff_async, streamed": lambda pipe, fails=False: asyncio.run(
        _astream(_crew(pipe, fails, stream=True), "kickoff_async")),
    "akickoff, streamed": lambda pipe, fails=False: asyncio.run(
        _astream(_crew(pipe, fails, stream=True), "akickoff")),
}
AGENTS = {
    "Agent.kickoff": lambda pipe, fails=False: _agent(pipe, fails=fails).kickoff(QUESTION).raw,
    "Agent.akickoff": lambda pipe, fails=False: asyncio.run(_agent(pipe, fails=fails).akickoff(QUESTION)).raw,
    "Agent.kickoff_async": lambda pipe, fails=False: asyncio.run(
        _agent(pipe, fails=fails).kickoff_async(QUESTION)).raw,
    "Agent.kickoff in an event loop": lambda pipe, fails=False: asyncio.run(_in_a_loop(pipe, fails)),
}
WAYS = {**CREWS, **AGENTS}


def _runs() -> List[Any]:
    import decimalai

    decimalai.flush()
    return harness._sent()


def _shape(trace: Any) -> List[Any]:
    """Each step's name and type, and the step it is in, in order."""
    names = {span.id: span.name for span in trace.spans}
    return sorted((span.name, span.span_type.value, names.get(span.parent_span_id) or "")
                  for span in trace.spans)


@pytest.mark.parametrize("way", WAYS)
def test_one_job_is_one_run(pipe, way):
    from decimalai.generic import start_trace

    seen: List[Any] = []
    harness._instrument(on_trace=seen.append)
    with start_trace(agent_name="session", auto_send=False) as outer:
        assert WAYS[way](pipe) == ANSWER

    (trace,) = _runs()
    assert [t.id for t in seen] == [trace.id]
    assert trace.parent_trace_id == outer.get_trace_id()
    assert (trace.status, trace.final_output_preview) == (Status.SUCCESS, ANSWER)
    assert ("an opened box" if way in CREWS else QUESTION) in trace.user_input_preview
    twin = "Desk.kickoff" if way in CREWS else "Support.kickoff"
    assert [s.name for s in trace.spans if s.parent_span_id is None] == [twin]


@pytest.mark.parametrize("ways, twin", [(CREWS, "kickoff"), (AGENTS, "Agent.kickoff")], ids=["crew", "agent"])
def test_every_way_leaves_the_same_steps_and_version(pipe, ways, twin):
    import decimalai._config as cfg

    left = {}
    for way, run in ways.items():
        cfg._client.reset_mock()
        run(pipe)
        (trace,) = _runs()
        versions = [call.args[0].manifest_hash for call in cfg._client.register_manifest.call_args_list]
        left[way] = (_shape(trace), trace.user_input_preview, versions)
    steps = left[twin][0]
    assert sum(kind == "llm" for _, kind, _ in steps) == (2 if twin == "kickoff" else 1)
    if twin == "kickoff":
        assert {"Support._execute_core", "Checker._execute_core"} <= {name for name, _, _ in steps}
    for way, (shape, question, versions) in left.items():
        assert (shape, question) == left[twin][:2], way
        assert way == twin or not versions, f"{way} made another version of the agent"


@pytest.mark.parametrize("way", WAYS)
def test_a_job_that_fails_is_one_failed_run_and_the_same_error(pipe, way):
    harness._instrument()
    with pytest.raises(RuntimeError, match="the model failed"):
        WAYS[way](pipe, fails=True)
    (trace,) = _runs()
    assert trace.status == Status.ERROR and "the model failed" in trace.error_message


def test_crews_side_by_side_stay_apart(pipe):
    async def both():
        return await asyncio.gather(*(_crew(pipe).akickoff(inputs={"what": what}) for what in ("a box", "a lamp")))

    harness._instrument()
    assert [r.raw for r in asyncio.run(both())] == [ANSWER, ANSWER]
    runs = _runs()
    assert sorted(t.user_input_preview for t in runs) == ['{"what": "a box"}', '{"what": "a lamp"}']
    assert [len(t.llm_calls) for t in runs] == [2, 2]


def test_a_crew_nobody_records_runs_as_it_did(pipe):
    """The instrumentor off, or OpenTelemetry told to stand aside."""
    from openinference.instrumentation.crewai import CrewAIInstrumentor
    from opentelemetry.instrumentation.utils import suppress_instrumentation

    with suppress_instrumentation():
        assert [run(pipe) for run in WAYS.values()] == [ANSWER] * len(WAYS)
    CrewAIInstrumentor().uninstrument()
    assert [run(pipe) for run in WAYS.values()] == [ANSWER] * len(WAYS)
    assert not any("kickoff" in s.name for t in _runs() for s in t.spans)


class _AsksForATool(_ScriptedLLM):
    def call(self, messages, *_: Any, **__: Any):
        super().call(messages)
        if any(message["role"] == "tool" for message in messages):
            return "It is on its way."
        return [{"id": "c1", "type": "function", "function": {"name": "look_up", "arguments": '{"order": "A1"}'}}]

    def supports_function_calling(self) -> bool:
        return True


def test_a_tool_that_logs_itself_works_and_is_on_the_run_once(pipe, caplog, monkeypatch):
    """It raised, so CrewAI told the model that the tool had broken. The others: test_logging_a_tool_in_a_frameworks_run.py."""
    from crewai.tools import tool

    import decimalai
    import decimalai.skill_router as skill_router
    from decimalai.otel import _AgentNameStamper

    pipe.provider.add_span_processor(_AgentNameStamper())  # as init(crewai=True) has it

    @tool("look_up")
    def look_up(order: str) -> str:
        """Look an order up."""
        decimalai.log_tool_call(name="look_up", input={"order": order}, output="on its way")
        return "on its way"

    monkeypatch.setattr(skill_router, "_told_once", set())
    harness._instrument()
    agent = Agent(role="Support", goal="Resolve the ticket", backstory="You are terse.", tools=[look_up],
                  llm=_AsksForATool(model="scripted-stub", tracer=pipe.other))
    with caplog.at_level("WARNING", logger="decimalai"):
        Crew(name="Desk", agents=[agent], tasks=[
            Task(description="Where is A1?", expected_output="where it is", agent=agent)]).kickoff()
    (trace,) = _runs()
    assert [(step.name, step.status.value, step.output_preview) for step in trace.spans
            if step.span_type.value == "tool"] == [("look_up", "success", "on its way")]
    assert caplog.text.count("log_tool_call() added nothing here: CrewAI's tools") == 1


class _HeardLLM(_ScriptedLLM):
    """The span of a call holds the request, as the OpenAI instrumentor's does."""

    def call(self, messages, *_: Any, **__: Any):
        with self.tracer.start_as_current_span("ChatCompletion", attributes={
                "openinference.span.kind": "LLM", "llm.model_name": "gpt-5.4-mini",
                "llm.input_messages.0.message.role": "user",
                "llm.input_messages.0.message.content": str(messages[-1]["content"])}):
            return f"Thought: I know it\nFinal Answer: {ANSWER}"


@pytest.mark.parametrize("start", [
    lambda crew: crew.kickoff(),
    lambda crew: asyncio.run(crew.kickoff_async()),
    lambda crew: asyncio.run(crew.akickoff()),
], ids=["kickoff", "kickoff_async", "akickoff"])
def test_a_job_with_no_inputs_shows_what_its_first_task_asked(pipe, start):
    """kickoff_async() records an empty input, and the run's question read "{}"."""
    harness._instrument()
    agent = Agent(role="Support", goal="Resolve the ticket", backstory="You are terse.",
                  llm=_HeardLLM(model="scripted-stub", tracer=pipe.other))
    start(Crew(agents=[agent], tasks=[Task(description=QUESTION, expected_output="the fee", agent=agent)]))
    (run,) = _runs()
    assert QUESTION in run.user_input_preview
