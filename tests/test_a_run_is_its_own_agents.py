"""A run is its agent's own: what it was asked, what it answered, its model, and whether it failed.

An agent rarely works alone. A tool asks another agent, a callback has one check the answer, a tool breaks and
the model is told. Each integration watches all of that go by, and some of it ended up as the run's: a checker's
verdict as what the customer was told, a helper's question as what the customer asked, and a run that answered
counted as failed because a tool had failed on the way. Failed runs are never training data, and they are the
error rate that alarms go by.

Every framework here is the real one. Only the model is scripted.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List

import pytest

import tests.test_a_run_goes_under_the_version_it_ran as harness
from decimalai._text_free import trace_without_text

ASKED, ANSWERED = "Where is order 4312?", "It left on Monday."
DIG, FOUND, VERDICT = "Dig for order 4312.", "The digger found it.", "The checker says it is fine."

AT_ONCE, TOOL_FAILS = "it answers at once", "a tool fails, and the model is told"
#: LangChain's handle_tool_error, the ``status: error`` ADK's docs have a tool return, LlamaIndex's ToolOutput.
TOOL_SAYS_SO = "a tool returns that it failed"
ASKS, ASKED_FAILS = "a tool asks another agent", "that agent fails, and the tool gets over it"
CHECKED_BEFORE, CHECKED_AFTER = "another agent checks the question", "another agent checks the answer"
CHECK_FAILS = "that check fails, and nobody minds"
#: What can happen on the way in each framework. The agent answers every time.
ON_THE_WAY = {
    "Pydantic AI": [AT_ONCE, TOOL_FAILS, ASKS, ASKED_FAILS, CHECKED_BEFORE, CHECKED_AFTER, CHECK_FAILS],
    "LangChain": [AT_ONCE, TOOL_FAILS, TOOL_SAYS_SO, ASKS, ASKED_FAILS, CHECKED_BEFORE, CHECKED_AFTER, CHECK_FAILS],
    "Google ADK": [AT_ONCE, TOOL_FAILS, TOOL_SAYS_SO, ASKS, ASKED_FAILS],
    "Claude Agent SDK": [AT_ONCE, TOOL_FAILS, ASKS, ASKED_FAILS],
    "LlamaIndex": [AT_ONCE, TOOL_FAILS, TOOL_SAYS_SO, ASKS, ASKED_FAILS],
    "CrewAI": [AT_ONCE, TOOL_FAILS, ASKS, CHECKED_AFTER],
}
MODEL_DOWN, TOOL_ENDS_IT = "its model is down", "a tool fails, and nothing catches it"
#: What ends a run there without an answer.
IT_FAILS = {
    "Pydantic AI": [MODEL_DOWN, TOOL_ENDS_IT],
    "LangChain": [MODEL_DOWN, TOOL_ENDS_IT],
    "Google ADK": [MODEL_DOWN, TOOL_ENDS_IT],
    "Claude Agent SDK": [MODEL_DOWN],
    "LlamaIndex": [MODEL_DOWN],
    "CrewAI": [MODEL_DOWN],
}
#: The tool the agent's model asks for first, if any.
CALLS = {TOOL_FAILS: "look_up_order", TOOL_SAYS_SO: "look_up_order", TOOL_ENDS_IT: "look_up_order",
         ASKS: "digger", ASKED_FAILS: "digger"}
#: What it asks to look up. "digger" takes nothing.
ORDER: Dict[str, Any] = {"order_id": "4312", "fields": ["state", "eta"]}


class Platform(harness.Platform):
    def __init__(self) -> None:
        super().__init__()
        self.versions: Dict[str, Any] = {}
        self.sent: List[Any] = []

    def register_manifest(self, snapshot: Any) -> Dict[str, Any]:
        version = f"{snapshot.agent_name}@{snapshot.manifest_hash[:12]}"
        self.versions[version] = snapshot
        return {"manifest_id": version, "status": "ok"}

    def ingest_trace(self, run: Any) -> Dict[str, Any]:
        self.sent.append(run)
        return {"id": str(run.id)}

    def runs_of(self, of: str = "support") -> List[Any]:
        self.send()
        assert self.lost == []
        return [run for run in self.sent if run.agent_name == of]

    def models(self, run: Any) -> List[str]:
        """The models of the version a run is filed under."""
        return [part.schema_json.get("model") or part.schema_json.get("name")
                for part in self.versions[run.manifest_id].components if part.component_type == "model"]


@pytest.fixture
def platform(monkeypatch, tmp_path) -> Platform:
    return harness.connected(Platform(), monkeypatch, tmp_path)


# ── the agent "support" of each framework, and what happens on its way ─────────────────────────────


def _watched_by_opentelemetry() -> Any:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from decimalai.otel import DecimalSpanExporter

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(DecimalSpanExporter(agent_name="support")))
    return provider


def _pydantic_ai(monkeypatch: Any) -> Callable[..., Any]:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent, ModelRetry
    from pydantic_ai.capabilities import Instrumentation
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.instrumented import InstrumentationSettings

    watched = [Instrumentation(settings=InstrumentationSettings(tracer_provider=_watched_by_opentelemetry()))]

    def agent(name: str, says: Any, calls: Any = None, down: bool = False, **more: Any) -> Any:
        def model(messages: Any, info: Any) -> Any:
            if down:
                raise RuntimeError("no such model")
            if calls and len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart(calls, ORDER if "look" in calls else {})])
            if info.output_tools:
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, says)])
            return ModelResponse(parts=[TextPart(says)])

        return Agent(FunctionModel(model, model_name=f"{name}-model"), name=name, capabilities=watched, **more)

    def run(way: str, says: Any = ANSWERED, **more: Any) -> Any:
        support = agent("support", says, CALLS.get(way), way == MODEL_DOWN, instructions="You help.", **more)
        digger = agent("digger", FOUND, down=way == ASKED_FAILS)
        checker = agent("checker", VERDICT, down=way == CHECK_FAILS, instructions="You check.")

        def look_up_order(order_id: str, fields: List[str]) -> str:
            raise (RuntimeError if way == TOOL_ENDS_IT else ModelRetry)("no such order")

        async def ask_the_digger() -> str:
            try:
                return (await digger.run(DIG)).output
            except Exception:
                return "nothing found"

        async def check(answer: Any) -> Any:
            with contextlib.suppress(RuntimeError):
                await checker.run(f"Is this fine? {answer}")
            return answer

        async def after_checking() -> str:
            await checker.run(f"Is this allowed? {ASKED}")
            return "Be kind."

        if way in CALLS:
            support.tool_plain(name=CALLS[way])(look_up_order if "look" in CALLS[way] else ask_the_digger)
        if way in (CHECKED_AFTER, CHECK_FAILS):
            support.output_validator(check)
        if way == CHECKED_BEFORE:
            support.instructions(after_checking)
        return support.run_sync(ASKED).output

    return run


def _langchain(monkeypatch: Any) -> Callable[..., Any]:
    harness._langchain(monkeypatch)  # which starts the integration afresh
    pytest.importorskip("langchain.agents")
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware, ToolRetryMiddleware
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import ToolException, tool

    import decimalai.langchain as lc

    class Model(BaseChatModel):
        model: str
        says: str
        calls: Any = None
        down: bool = False

        @property
        def _llm_type(self) -> str:
            return "scripted"

        @property
        def _identifying_params(self) -> Dict[str, Any]:
            return {"model": self.model}

        def bind_tools(self, tools: Any, **_: Any) -> Any:
            return self.bind(tools=[{"type": "function", "function": {
                "name": each.name, "description": "", "parameters": {}}} for each in tools])

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any) -> Any:
            if self.down:
                raise RuntimeError("no such model")
            asks = self.calls and not isinstance(messages[-1], ToolMessage)
            message = AIMessage("", tool_calls=[{
                "name": self.calls, "args": ORDER if "look" in self.calls else {}, "id": "c1"}]) if asks \
                else AIMessage(self.says)
            return ChatResult(generations=[ChatGeneration(message=message)])

    def run(way: str, messages: Any = None) -> Any:
        digger = create_agent(Model(model="digger-model", says=FOUND, down=way == ASKED_FAILS), name="digger")
        checker = create_agent(Model(model="checker-model", says=VERDICT, down=way == CHECK_FAILS), name="checker")

        @tool("look_up_order")
        def look_up_order(order_id: str, fields: List[str]) -> str:
            """Look up an order."""
            raise (ToolException if way == TOOL_SAYS_SO else RuntimeError)("no such order")

        look_up_order.handle_tool_error = True

        @tool("digger")
        def ask_the_digger() -> str:
            """Ask the digger."""
            try:
                return digger.invoke({"messages": [("user", DIG)]})["messages"][-1].content
            except Exception:
                return "nothing found"

        class Checks(AgentMiddleware):
            def before_agent(self, state: Any, runtime: Any) -> None:
                if way == CHECKED_BEFORE:
                    checker.invoke({"messages": [("user", "Is this allowed?")]})

            def after_agent(self, state: Any, runtime: Any) -> None:
                if way in (CHECKED_AFTER, CHECK_FAILS):
                    with contextlib.suppress(RuntimeError):
                        checker.invoke({"messages": [("user", "Is this fine?")]})

        middleware = [Checks()] if way in (CHECKED_BEFORE, CHECKED_AFTER, CHECK_FAILS) else []
        if way == TOOL_FAILS:
            middleware = [ToolRetryMiddleware(max_retries=1, initial_delay=0, on_failure="continue")]
        support = create_agent(
            Model(model="support-model", says=ANSWERED, calls=CALLS.get(way), down=way == MODEL_DOWN), name="support",
            tools=[each for each in (look_up_order, ask_the_digger) if each.name == CALLS.get(way)],
            system_prompt="You help.", middleware=middleware)
        return support.invoke({"messages": messages or [{"role": "user", "content": ASKED}]},
                              config={"callbacks": [lc.CallbackHandler(agent_name="support")]})

    return run


def _adk(monkeypatch: Any) -> Callable[..., Any]:
    harness._adk(monkeypatch)  # which starts the integration afresh
    from google.adk.agents import LlmAgent
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins import ReflectAndRetryToolPlugin
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools.agent_tool import AgentTool
    from google.genai import types

    import decimalai.adk as adk

    class Model(BaseLlm):
        says: str = ""
        calls: str = ""
        down: bool = False

        async def generate_content_async(self, llm_request: Any, stream: bool = False) -> Any:
            if self.down:
                raise RuntimeError("no such model")
            last = llm_request.contents[-1].parts[-1]
            asks = self.calls and not last.function_response
            args = {"request": DIG} if self.calls == "digger" else ORDER
            part = types.Part(function_call=types.FunctionCall(name=self.calls, args=args, id="c1")) if asks \
                else types.Part(text=self.says)
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

    def run(way: str, plugin: Any = None) -> None:
        def look_up_order(order_id: str, fields: List[str]) -> Any:
            """Look up an order."""
            if way == TOOL_SAYS_SO:
                return {"status": "error", "error_message": "no such order"}
            raise RuntimeError("no such order")

        digger = LlmAgent(name="digger", description="Digs.", instruction="You dig.",
                          model=Model(model="digger-model", says=FOUND, down=way == ASKED_FAILS))
        support = LlmAgent(
            name="support", instruction="You help.",
            model=Model(model="support-model", says=ANSWERED, calls=CALLS.get(way, ""), down=way == MODEL_DOWN),
            tools=[AgentTool(digger) if CALLS[way] == "digger" else look_up_order] if way in CALLS else [])
        plugins = [plugin or adk.DecimalAIPlugin(agent_name="support")]
        if way in (TOOL_FAILS, ASKED_FAILS):
            plugins.append(ReflectAndRetryToolPlugin(max_retries=2))
        runner = Runner(app_name="shop", agent=support, session_service=InMemorySessionService(), plugins=plugins)

        async def turn() -> None:
            session = await runner.session_service.create_session(app_name="shop", user_id="u")
            async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=types.Content(
                    role="user", parts=[types.Part(text=ASKED)])):
                pass

        asyncio.run(turn())

    return run


def _claude_agent_sdk(monkeypatch: Any) -> Callable[..., Any]:
    pytest.importorskip("claude_agent_sdk")
    harness._claude_agent_sdk(monkeypatch)  # which starts the integration afresh
    from claude_agent_sdk import (
        AgentDefinition,
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    import decimalai.claude_agent_sdk as cas

    options = ClaudeAgentOptions(system_prompt="You help.", model="support-model", agents={
        "digger": AgentDefinition(description="Digs.", prompt="You dig.", model="digger-model")})

    def says(*blocks: Any, model: str = "support-model", **more: Any) -> Any:
        return AssistantMessage(content=list(blocks), model=model, **more)

    def told(call: str, text: str, is_error: bool = False, **more: Any) -> Any:
        return UserMessage(content=[ToolResultBlock(call, text, is_error=is_error)], **more)

    def stream(way: str) -> List[Any]:
        digger = {"model": "digger-model", "parent_tool_use_id": "c1"}
        ask = says(ToolUseBlock("c1", "Agent", {"subagent_type": "digger", "description": "dig", "prompt": DIG}))
        dug = [ask, says(ToolUseBlock("c2", "Grep", {"pattern": "4312"}), **digger),
               told("c2", "line 12", parent_tool_use_id="c1"), says(TextBlock(FOUND), **digger)]
        before = {
            TOOL_FAILS: [says(ToolUseBlock("c1", "look_up_order", ORDER)), told("c1", "no such file", True)],
            ASKS: [*dug, told("c1", FOUND)],
            ASKED_FAILS: [*dug[:-1], told("c1", "the agent stopped", True)],
        }.get(way, [])
        down = way == MODEL_DOWN
        return [SystemMessage(subtype="init", data={"session_id": "s"}), *before,
                *([] if down else [says(TextBlock(ANSWERED))]),
                ResultMessage(subtype="error_during_execution" if down else "success", duration_ms=1, duration_api_ms=1,
                              is_error=down, num_turns=1, session_id="s", result=None if down else ANSWERED,
                              errors=["no such model"] if down else None)]

    def run(way: str, messages: Any = None) -> None:
        async def arriving() -> Any:
            for message in messages or stream(way):
                yield message

        async def turn() -> None:
            async for _ in cas.trace_stream(arriving(), agent_name="support", user_input=ASKED, options=options):
                pass

        asyncio.run(turn())

    run.stream = stream  # type: ignore[attr-defined]
    return run


def _llamaindex(monkeypatch: Any) -> Callable[..., Any]:
    pytest.importorskip("llama_index.core")
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.instrumentation import get_dispatcher
    from llama_index.core.base.llms.types import ToolCallBlock
    from llama_index.core.llms import ChatMessage, CompletionResponse, LLMMetadata
    from llama_index.core.llms.callbacks import llm_completion_callback
    from llama_index.core.llms.mock import MockFunctionCallingLLM
    from llama_index.core.tools import FunctionTool, ToolOutput

    from decimalai.llamaindex import instrument

    root = get_dispatcher()
    monkeypatch.setattr(root, "span_handlers", list(root.span_handlers))
    monkeypatch.setattr(root, "event_handlers", list(root.event_handlers))
    instrument(agent_name="support")

    class Model(MockFunctionCallingLLM):
        """LlamaIndex's own mock, which streams, reports and asks for tools as its real models do."""
        model: str = ""
        says: str = ""
        calls: Any = None
        down: bool = False

        @property
        def metadata(self) -> Any:
            return LLMMetadata(model_name=self.model, is_function_calling_model=True, is_chat_model=True)

        def _get_response_generator(self) -> Any:
            return self.reply

        def reply(self, messages: Any, **_: Any) -> Any:
            if self.down:
                raise RuntimeError("no such model")
            if self.calls and messages[-1].role.value != "tool":
                return ChatMessage(role="assistant", blocks=[ToolCallBlock(
                    tool_call_id="c1", tool_name=self.calls, tool_kwargs=ORDER if "look" in self.calls else {})])
            return ChatMessage(self.says, role="assistant")

        @llm_completion_callback()
        async def acomplete(self, prompt: Any, formatted: bool = False, **_: Any) -> Any:
            return CompletionResponse(text=self.says)

    def agent(name: str, says: str, tools: Any = (), **model: Any) -> Any:
        return FunctionAgent(name=name, description=name, system_prompt=f"You are {name}.", tools=list(tools),
                             llm=Model(model=f"{name}-model", says=says, **model))

    def run(way: str) -> str:
        digger = agent("digger", FOUND, down=way == ASKED_FAILS)

        def look_up_order(order_id: str, fields: List[str]) -> str:
            """Look up an order."""
            if way == TOOL_SAYS_SO:
                return "no such order"
            raise RuntimeError("no such order")

        def is_no_answer(said: Any) -> Any:
            return ToolOutput(tool_name="look_up_order", content=said, raw_input={}, is_error=True)

        async def ask_the_digger() -> str:
            """Ask the digger."""
            try:
                return str(await digger.run(DIG))
            except Exception:
                return "nothing found"

        ask_the_digger.__name__ = "digger"
        tools = [FunctionTool.from_defaults(look_up_order, callback=is_no_answer) if CALLS[way] == "look_up_order"
                 else ask_the_digger] if way in CALLS else []
        support = agent("support", ANSWERED, tools, calls=CALLS.get(way), down=way == MODEL_DOWN)

        async def turn() -> str:
            return str(await support.run(ASKED))

        return asyncio.run(turn())

    run.agent, run.Model = agent, Model  # type: ignore[attr-defined]
    return run


def _crewai(monkeypatch: Any) -> Callable[..., Any]:
    pytest.importorskip("crewai")
    pytest.importorskip("openinference.instrumentation.crewai")
    from crewai import LLM, Agent, Crew, Task
    from crewai.tools import tool
    from openinference.instrumentation.crewai import CrewAIInstrumentor
    OpenAIInstrumentor = pytest.importorskip("openinference.instrumentation.openai").OpenAIInstrumentor

    provider = _watched_by_opentelemetry()

    class OpenAI(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            said, tools = body["messages"], [each["function"]["name"] for each in body.get("tools") or []]
            message: Dict[str, Any] = {"role": "assistant", "content": {
                "support-model": ANSWERED, "digger-model": FOUND}.get(body["model"], "")}
            if "guardrail" in json.dumps(said).lower():
                message["content"] = json.dumps({"valid": True, "feedback": None})
            elif body["model"] == "support-model" and tools and not any(m["role"] == "tool" for m in said):
                args = {"task": DIG, "context": "none", "coworker": "digger"} if "elegate" in tools[0] else ORDER
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": tools[0], "arguments": json.dumps(args)}}]}
            down = body["model"] == "no-model"
            answer = json.dumps({"error": {"message": "no such model"}} if down else {
                "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}).encode()
            self.send_response(404 if down else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    server = ThreadingHTTPServer(("127.0.0.1", 0), OpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    @tool("look_up_order")
    def look_up_order(order_id: str, fields: list) -> str:
        """Look up an order."""
        raise RuntimeError("no such order")

    def agent(name: str, model: str = "", **more: Any) -> Any:
        return Agent(role=name, goal="Help", backstory=f"You are {name}.", verbose=False, **more, llm=LLM(
            model=f"openai/{model or name + '-model'}", api_key="x", temperature=0.0,
            base_url=f"http://127.0.0.1:{server.server_port}/v1"))

    def run(way: str) -> str:
        support = agent("support", "no-model" if way == MODEL_DOWN else "", allow_delegation=way == ASKS,
                        tools=[look_up_order] if way == TOOL_FAILS else [])
        task = Task(description=ASKED, expected_output="An answer", agent=support,
                    **({"guardrail": "The answer is polite (guardrail)"} if way == CHECKED_AFTER else {}))
        crew = Crew(agents=[support, agent("digger")] if way == ASKS else [support], tasks=[task], verbose=False, memory=False)
        watching = [CrewAIInstrumentor(), OpenAIInstrumentor()]
        for each in watching:
            each.instrument(tracer_provider=provider)
        try:
            return str(crew.kickoff())
        finally:
            for each in watching:
                each.uninstrument()

    return run


FRAMEWORKS: Dict[str, Callable[[Any], Callable[..., Any]]] = {
    "Pydantic AI": _pydantic_ai, "LangChain": _langchain, "Google ADK": _adk, "Claude Agent SDK": _claude_agent_sdk,
    "LlamaIndex": _llamaindex, "CrewAI": _crewai,
}


# ── the tests ──────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("framework, way", [(framework, way) for framework, ways in ON_THE_WAY.items() for way in ways])
def test_a_run_that_answers_is_its_agents(platform, monkeypatch, framework, way):
    FRAMEWORKS[framework](monkeypatch)(way)
    (run,) = platform.runs_of()
    assert ASKED in run.user_input_preview and DIG not in run.user_input_preview
    assert (run.final_output_preview, run.final_output or ANSWERED) == (ANSWERED, ANSWERED)
    assert platform.models(run) == ["support-model"]
    assert run.status.value == "success", "a failure the agent got over failed its run"


@pytest.mark.parametrize("framework, way", [(framework, way) for framework, ways in ON_THE_WAY.items()
                                            for way in ways if way in (TOOL_FAILS, TOOL_SAYS_SO)])
def test_a_tool_that_failed_reads_as_failed(platform, monkeypatch, framework, way):
    """All 105 failed calls of one agent looked fine: LangChain hands the error back as the tool's answer."""
    FRAMEWORKS[framework](monkeypatch)(way)
    (run,) = platform.runs_of()
    assert {step.status.value for step in run.spans if step.span_type.value == "tool"} == {"error"}
    assert {call.status.value for turn in run.llm_calls for call in turn.tool_calls} == {"error"}


@pytest.mark.parametrize("framework", ON_THE_WAY)
def test_what_a_model_asks_of_a_tool_is_a_call_and_not_its_words(platform, monkeypatch, framework):
    """Repair renames a call's inputs by their names, and a training row says what the model said."""
    FRAMEWORKS[framework](monkeypatch)(TOOL_FAILS)
    (run,) = platform.runs_of()
    asking, *_, last = run.llm_calls
    assert [(call.tool_name, call.args) for call in asking.tool_calls] == [("look_up_order", ORDER)]
    assert not (asking.output or {}).get("content"), "the model said nothing beside its call"
    turns = [message for message in last.rendered_input or [] if message["role"] in ("assistant", "model")]
    assert not any(turn.get("content") for turn in turns), "a later turn's messages say that the model said it"
    assert all(turn.get("tool_calls") for turn in turns), "a later turn's messages hold an answer of nothing"


@pytest.mark.parametrize("framework", [framework for framework, ways in ON_THE_WAY.items() if ASKS in ways])
def test_what_a_helper_says_is_said_inside_the_tool_that_asked_it(platform, monkeypatch, framework):
    """That is how a training set tells the agent's turns from its helper's: all that LlamaIndex's calls share is one run."""
    FRAMEWORKS[framework](monkeypatch)(ASKS)
    (run,) = platform.runs_of()
    steps = {step.id: step for step in run.spans}

    def in_a_tool(step):
        above = steps.get(step.parent_span_id)
        return above is not None and (above.span_type.value == "tool" or in_a_tool(above))

    own = [turn for turn in run.llm_calls if not (turn.span_id in steps and (steps[turn.span_id].span_type.value == "tool" or in_a_tool(steps[turn.span_id])))]
    asked = [call.tool_name for turn in own for call in turn.tool_calls or []]
    assert [step.name for step in run.spans if step.span_type.value == "tool" and not in_a_tool(step)] == asked and len(asked) == 1
    said = [(turn.output or {}).get("content") for turn in own]
    assert [words for words in said if words] == [ANSWERED]


@pytest.mark.parametrize("framework, way", [(framework, way) for framework, ways in IT_FAILS.items() for way in ways])
def test_a_run_that_does_not_answer_failed(platform, monkeypatch, framework, way):
    run = FRAMEWORKS[framework](monkeypatch)
    with contextlib.suppress(Exception):
        run(way)
    (sent,) = platform.runs_of()
    assert sent.status.value == "error"
    assert ASKED in sent.user_input_preview and not sent.final_output and not sent.final_output_preview
    why = "no such order" if way == TOOL_ENDS_IT else "no such model"
    assert why in sent.error_message
    payload = sent.model_dump(mode="json")
    assert why in json.dumps(payload) and why not in json.dumps(trace_without_text(payload))  # send_text=False
    assert not [call for turn in sent.llm_calls for call in turn.tool_calls if call.status.value != "error"]


# ── no framework: one call of a provider's own client ───────────────────────────────────────────────

#: Longer than what a run keeps of its question.
SYSTEM = "You are the support agent of a shop that sells kettles. " * 8
CLIENTS = {"OpenAI chat": "gpt-4o-mini", "OpenAI responses": "gpt-4o-mini", "Anthropic": "claude-haiku-5-5",
           "Gemini": "gemini-3.5-flash"}


@pytest.fixture
def ask(request: Any) -> Callable[..., None]:
    """A chat's second question to a client, which answers unless its provider is down."""
    def ask(client: str, down: bool) -> None:
        said, model = [("user", "Hi"), ("assistant", "Hello!"), ("user", ASKED)], CLIENTS[client]
        usage = {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13}

        def over(http: Any, answer: Any) -> Any:
            refused = {"error": {"type": "api_error", "code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}
            return http.Client(transport=http.MockTransport(
                lambda sent: http.Response(503 if down else 200, json=refused if down else answer)))

        def watch(instrumentor: Any) -> None:
            instrumentor.instrument(tracer_provider=_watched_by_opentelemetry())
            request.addfinalizer(instrumentor.uninstrument)

        if client.startswith("OpenAI"):
            openai, http = pytest.importorskip("openai"), pytest.importorskip("httpx2")
            OpenAIInstrumentor = pytest.importorskip("openinference.instrumentation.openai").OpenAIInstrumentor

            watch(OpenAIInstrumentor())
            turns = [{"role": role, "content": text} for role, text in said]
            if client == "OpenAI chat":
                openai.OpenAI(api_key="x", max_retries=0, http_client=over(http, {
                    "id": "x", "object": "chat.completion", "created": 0, "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ANSWERED}}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
                })).chat.completions.create(model=model, messages=[{"role": "system", "content": SYSTEM}, *turns])
            else:
                openai.OpenAI(api_key="x", max_retries=0, http_client=over(http, {
                    "id": "x", "object": "response", "created_at": 0, "model": model, "status": "completed",
                    "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": ANSWERED, "annotations": []}]}],
                    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "usage": {
                        **usage, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
                })).responses.create(model=model, instructions=SYSTEM, input=turns)
        elif client == "Anthropic":
            anthropic, http = pytest.importorskip("anthropic"), pytest.importorskip("httpx2")
            AnthropicInstrumentor = pytest.importorskip("openinference.instrumentation.anthropic").AnthropicInstrumentor

            watch(AnthropicInstrumentor())
            anthropic.Anthropic(api_key="x", max_retries=0, timeout=30, http_client=over(http, {
                "id": "x", "type": "message", "role": "assistant", "model": model, "stop_reason": "end_turn",
                "stop_sequence": None, "content": [{"type": "text", "text": ANSWERED}],
                "usage": {"input_tokens": 9, "output_tokens": 4},
            })).messages.create(model=model, max_tokens=64, system=SYSTEM,
                                messages=[{"role": role, "content": text} for role, text in said])
        else:
            genai, http = pytest.importorskip("google.genai"), pytest.importorskip("httpx")
            instrumentation = pytest.importorskip("openinference.instrumentation.google_genai")
            from google.genai import types

            watch(instrumentation.GoogleGenAIInstrumentor())
            gemini = genai.Client(api_key="x", http_options=types.HttpOptions(httpx_client=over(http, {
                "modelVersion": model, "candidates": [
                    {"content": {"role": "model", "parts": [{"text": ANSWERED}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13}})))
            gemini.models.generate_content(
                model=model, config=types.GenerateContentConfig(system_instruction=SYSTEM), contents=[
                    {"role": "model" if role == "assistant" else role, "parts": [{"text": text}]} for role, text in said])

    return ask


@pytest.mark.parametrize("down", [False, True], ids=["it answers", "its provider is down"])
@pytest.mark.parametrize("client", CLIENTS)
def test_one_call_of_a_providers_client_is_a_whole_run(platform, ask, client, down):
    """Its question is what the customer asked last: not the prompt that goes before it, nor how the chat began."""
    with pytest.raises(Exception, match="overloaded") if down else contextlib.nullcontext():
        ask(client, down)
    (run,) = platform.runs_of()
    (call,) = run.llm_calls
    assert (run.user_input_preview, platform.models(run)) == (ASKED, [CLIENTS[client]])
    assert (run.status.value, call.status.value, run.final_output) == (("error",) * 2 + (None,) if down
                                                                      else ("success",) * 2 + (ANSWERED,))
    assert "overloaded" in run.error_message if down else run.error_message is None
    assert "prompt" in [part.component_type for part in platform.versions[run.manifest_id].components]


#: What the OpenAI client is also asked, that no model answers.
CHECKS: Dict[str, Callable[[Any], Any]] = {
    "how long is it": lambda client: client.responses.input_tokens.count(model="gpt-4o-mini", input=ASKED),
    "is it allowed": lambda client: client.moderations.create(model="omni-moderation-latest", input=ASKED),
    "say it aloud": lambda client: client.audio.speech.create(model="gpt-4o-mini-tts", voice="alloy", input=ASKED),
}


@pytest.fixture
def openai_client(request: Any) -> Any:
    """OpenAI's client, watched as `decimalai.init(openai=True)` watches it. Every answer is made up here."""
    openai = pytest.importorskip("openai")
    OpenAIInstrumentor = pytest.importorskip("openinference.instrumentation.openai").OpenAIInstrumentor
    import openai._base_client as base

    http = getattr(base, "httpx2", None) or base.httpx  # what openai 3 and openai 2 are built on
    provider = _watched_by_opentelemetry()
    OpenAIInstrumentor().instrument(tracer_provider=provider)
    request.addfinalizer(OpenAIInstrumentor().uninstrument)
    usage = {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}

    def answer(sent: Any) -> Any:
        asked = json.loads(sent.content)
        chat = {"id": "x", "object": "chat.completion", "created": 0, "model": asked.get("model")}
        if sent.url.path.endswith("/input_tokens"):
            return http.Response(200, json={"object": "response.input_tokens", "input_tokens": 15})
        if sent.url.path.endswith("/moderations"):
            return http.Response(200, json={"id": "m", "model": asked["model"], "results": []})
        if sent.url.path.endswith("/speech"):
            return http.Response(200, content=b"RIFF")
        if asked.get("stream") and sent.url.path.endswith("/responses"):
            begun = {"id": "r", "object": "response", "created_at": 0, "model": asked["model"], "output": [],
                     "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "status": "in_progress"}
            events = [{"type": "response.created", "sequence_number": 0, "response": begun},
                      {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "m", "output_index": 0,
                       "content_index": 0, "delta": ANSWERED, "logprobs": []}]
            said = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=said.encode())
        if asked.get("stream"):
            told = (asked.get("stream_options") or {}).get("include_usage")
            chat["object"] = "chat.completion.chunk"
            chunks = [
                {**chat, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ANSWERED}, "finish_reason": None}]},
                {**chat, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                *([{**chat, "choices": [], "usage": usage}] if told else []),
            ]
            said = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=said.encode())
        return http.Response(200, json={
            **chat, "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ANSWERED}}],
            "usage": usage})

    client = openai.OpenAI(api_key="x", max_retries=0, http_client=http.Client(transport=http.MockTransport(answer)))
    client.watched_by = provider
    return client


@pytest.mark.parametrize("check", CHECKS)
def test_a_request_no_model_answers_is_not_a_model_call(platform, openai_client, check):
    """CrewAI asks how long a prompt is before it sends it, and that free check was stored as a model call."""
    from decimalai.otel import agent_run

    with agent_run("support", tracer_provider=openai_client.watched_by):
        CHECKS[check](openai_client)
        openai_client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": ASKED}])
    (run,) = platform.runs_of()
    assert [call.model_name for call in run.llm_calls] == ["gpt-4o-mini"]
    assert (platform.models(run), run.user_input_preview, run.final_output) == (["gpt-4o-mini"], ASKED, ANSWERED)
    # The check is a step of the run all the same.
    assert sorted(step.span_type.value for step in run.spans) == ["agent", "llm", "other"]


@pytest.fixture
def told_nothing_yet(monkeypatch: Any) -> None:
    import decimalai.otel as otel

    monkeypatch.setattr(otel, "_told_about_stream_usage", False)


def _stream(client: Any, **more: Any) -> None:
    for _ in client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": ASKED}], stream=True, **more):
        pass


def test_a_stream_without_token_counts_says_once_how_to_get_them(platform, openai_client, told_nothing_yet, caplog):
    with caplog.at_level(logging.WARNING, logger="decimalai.otel"):
        _stream(openai_client)
        _stream(openai_client)
    assert [run.llm_calls[0].input_tokens for run in platform.runs_of()] == [None, None]
    (line,) = [record.getMessage() for record in caplog.records if "token counts" in record.getMessage()]
    assert 'stream_options={"include_usage": True}' in line


def test_a_responses_stream_cut_short_is_not_told_to_ask_for_them(platform, openai_client, told_nothing_yet, caplog):
    """OpenAI answers `stream_options.include_usage` there with a 400, so the advice broke the program."""
    with caplog.at_level(logging.WARNING, logger="decimalai.otel"):
        for _ in openai_client.responses.create(model="gpt-4o-mini", input=ASKED, stream=True):
            pass
    (run,) = platform.runs_of()
    assert [call.input_tokens for call in run.llm_calls] == [None]
    assert "token counts" not in caplog.text


@pytest.mark.parametrize("call", ["a stream that asks for them", "a call that does not stream"])
def test_a_call_with_token_counts_says_nothing(platform, openai_client, told_nothing_yet, caplog, call):
    with caplog.at_level(logging.WARNING, logger="decimalai.otel"):
        if call == "a stream that asks for them":
            _stream(openai_client, stream_options={"include_usage": True})
        else:
            openai_client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": ASKED}])
    (run,) = platform.runs_of()
    assert (run.llm_calls[0].input_tokens, run.llm_calls[0].output_tokens) == (9, 4)
    assert "token counts" not in caplog.text


# ── what each framework has of its own ─────────────────────────────────────────────────────────────


def test_an_agent_adk_runs_as_a_tool_has_a_run_of_its_own(platform, monkeypatch):
    import decimalai.adk as adk

    _adk(monkeypatch)(ASKS)
    (support,), (digger,) = platform.runs_of(), platform.runs_of("digger")
    assert (digger.user_input_preview, digger.final_output_preview) == (DIG, FOUND)
    assert digger.parent_trace_id == str(support.id), "nothing says who asked"
    assert platform.models(digger) == ["digger-model"]

    # The one that asks can itself be another run's child, and what runs after a tool is nobody's helper.
    platform.sent.clear()
    _adk(monkeypatch)(ASKS, adk.DecimalAIPlugin(agent_name="support", parent_trace_id="the caller's"))
    _adk(monkeypatch)(AT_ONCE)
    first, second = platform.runs_of()
    assert first.parent_trace_id == "the caller's" and second.parent_trace_id is None
    assert platform.runs_of("digger")[-1].parent_trace_id == str(first.id)


def test_an_unfinished_claude_run_does_not_answer_with_a_sub_agents_words(platform, monkeypatch):
    run = _claude_agent_sdk(monkeypatch)
    run(ASKS, run.stream(ASKS)[:5])  # the process stopped reading while the sub-agent was at work
    assert [sent.final_output for sent in platform.runs_of()] == [None]


@pytest.mark.parametrize("way, calls", [(AT_ONCE, 1), (TOOL_FAILS, 2), (ASKS, 3)])
def test_a_llamaindex_agent_asks_its_model_as_often_as_it_does(platform, monkeypatch, caplog, way, calls):
    with caplog.at_level(logging.WARNING):
        _llamaindex(monkeypatch)(way)
    (run,) = platform.runs_of()
    assert len(run.llm_calls) == calls
    assert all(call.output["content"] or call.tool_calls for call in run.llm_calls)
    assert "propagation context" not in caplog.text, "every run of an agent warns, with a traceback"


def test_a_llamaindex_tool_that_wraps_another_is_used_once(platform, monkeypatch):
    _llamaindex(monkeypatch)
    from llama_index.core.query_engine import CustomQueryEngine
    from llama_index.core.tools import FunctionTool, adapt_to_async_tool

    def look_up_order(order_id: str) -> str:
        """Look up an order."""
        return FOUND

    inner = FunctionTool.from_defaults(look_up_order)
    shop = FunctionTool.from_defaults(lambda order_id: inner.call(order_id).content, name="ask_the_shop", description="Ask the shop.")

    class Support(CustomQueryEngine):
        def custom_query(self, question: str) -> str:
            return str(asyncio.run(adapt_to_async_tool(shop).acall(order_id="4312")))

    assert str(Support().query(ASKED)) == FOUND
    (run,) = platform.runs_of()
    assert [step.name for step in run.spans if step.span_type.value == "tool"] == ["ask_the_shop", "look_up_order"]


def test_what_a_llamaindex_program_was_asked(platform, monkeypatch):
    agents = _llamaindex(monkeypatch)
    from llama_index.core.llms import ChatMessage
    from llama_index.core.workflow import StartEvent, StopEvent, Workflow, step

    class Typed(StartEvent):
        tries: int
        question: str

    class Program(Workflow):
        @step
        async def answer(self, ev: StartEvent) -> StopEvent:
            return StopEvent(result=(await model.acomplete("Answer.")).text)

    class TypedProgram(Workflow):
        @step
        async def answer(self, ev: Typed) -> StopEvent:
            return StopEvent(result=(await model.acomplete("Answer.")).text)

    model = agents.Model(model="support-model", says=ANSWERED)
    earlier = [ChatMessage("Hi", role="user"), ChatMessage("Hello!", role="assistant")]
    asked = [ChatMessage(ASKED, role="user")]

    async def turns() -> None:
        support = agents.agent("support", ANSWERED)
        await support.run(user_msg=asked[0], chat_history=earlier)
        await support.run(chat_history=earlier + asked)
        await Program().run(question=ASKED, tries=3)
        await TypedProgram().run(start_event=Typed(tries=3, question=ASKED))

    asyncio.run(turns())
    model.chat([ChatMessage("You help.", role="system"), *earlier, *asked])
    assert [(run.user_input_preview, run.final_output_preview) for run in platform.runs_of()] == [(ASKED, ANSWERED)] * 5


def test_a_long_or_typed_answer_is_kept_whole(platform, monkeypatch):
    run = _pydantic_ai(monkeypatch)
    from pydantic import BaseModel

    class Verdict(BaseModel):
        fine: bool
        why: str

    long = "It left on Monday. " * 40
    run(AT_ONCE, long)
    run(AT_ONCE, {"fine": True, "why": long}, output_type=Verdict)
    text, typed = platform.runs_of()
    assert text.final_output == long and long.startswith(text.final_output_preview)
    assert json.loads(typed.final_output) == {"fine": True, "why": long}
    assert typed.final_output.startswith(typed.final_output_preview)


@pytest.mark.parametrize("way", [AT_ONCE, ASKS])
@pytest.mark.parametrize("called", [None, "give_verdict"])
def test_the_form_of_a_typed_answer_is_no_tool_of_the_agents(platform, monkeypatch, called, way):
    """Pydantic AI has the model hand a typed answer over by calling a tool made up for it. The version named it, so
    a pull request, which doesn't, was told that a tool had been removed."""
    run = _pydantic_ai(monkeypatch)
    from pydantic import BaseModel
    from pydantic_ai import ToolOutput

    class Verdict(BaseModel):
        fine: bool

    run(way, {"fine": True}, output_type=ToolOutput(Verdict, name=called) if called else Verdict)
    (ran,) = platform.runs_of()
    assert json.loads(ran.final_output) == {"fine": True}
    parts = platform.versions[ran.manifest_id].components
    assert [part.component_name for part in parts if part.component_type == "tool"] == ([CALLS[way]] if way in CALLS else [])


@pytest.mark.parametrize("message", [("user", ASKED), ["user", ASKED], ASKED], ids=["a pair", "a list", "a text"])
def test_a_question_langchain_takes_in_short_form(platform, monkeypatch, message):
    run = _langchain(monkeypatch)
    run(AT_ONCE, [message])
    run(AT_ONCE, message if isinstance(message, (str, tuple)) else [message])
    assert [sent.user_input_preview for sent in platform.runs_of()] == [ASKED, ASKED]


CHAINS = ["prompt | model", "prompt | model | parser", "model | parser", "model | parser, given messages", "looked up first",
          "two at once", "a function", "named"]


@pytest.mark.parametrize("how", ["invoke", "stream"])
@pytest.mark.parametrize("shape", CHAINS)
def test_what_a_langchain_chain_was_asked_and_answered(platform, monkeypatch, shape, how):
    """A chain that is no agent. Its outermost step has no name of its own unless it's given one, and was left
    out as noise. With it went the question: `model | parser` was asked what the model had answered."""
    harness._langchain(monkeypatch)
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

    import decimalai.langchain as lc

    asked, answered = 'Is "4312" on its way?\nI need it today.', 'Yes.\nIt is "on its way".'
    model, parser = GenericFakeChatModel(messages=iter([AIMessage(answered)] * 2)), StrOutputParser()
    prompt = ChatPromptTemplate.from_messages([("system", "You help."), ("user", "{question} {context}")])
    variables = {"question": asked, "context": "none"}
    looked_up = {"context": RunnableLambda(lambda _: "A page of the shop's rules. " * 20), "question": RunnablePassthrough()}
    chain, given = {
        "prompt | model": (prompt | model, variables),
        "prompt | model | parser": (prompt | model | parser, variables),
        "model | parser": (model | parser, asked),
        "model | parser, given messages": (model | parser, [HumanMessage("Hello"), HumanMessage(asked)]),
        "looked up first": (looked_up | prompt | model | parser, asked),
        "two at once": (RunnableParallel(a=model | parser, b=model | parser), asked),
        "a function": (RunnableLambda(lambda text: model.invoke(text).content), asked),
        "named": ((model | parser).with_config(run_name="shop"), asked),
    }[shape]
    config = {"callbacks": [lc.CallbackHandler(agent_name="support")]}
    chain.invoke(given, config=config) if how == "invoke" else list(chain.stream(given, config=config))
    (run,) = platform.runs_of()
    assert run.user_input_preview == (asked if given is not variables else json.dumps(variables))
    assert run.final_output == (answered if shape != "two at once" else json.dumps({"a": answered, "b": answered}))
    assert run.final_output_preview == run.final_output
    assert run.started_at <= min(call.started_at for call in run.llm_calls)


def test_one_plain_call_of_a_langchain_model(platform, monkeypatch):
    harness._langchain(monkeypatch)
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import decimalai.langchain as lc

    GenericFakeChatModel(messages=iter([AIMessage(ANSWERED)])).invoke(ASKED, config={"callbacks": [lc.CallbackHandler(agent_name="support")]})
    assert [run.user_input_preview for run in platform.runs_of()] == [ASKED]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="asyncio.TaskGroup is new in 3.11")
@pytest.mark.parametrize("how", ["invoke", "stream"])
def test_a_langchain_agent_that_fills_in_a_form_answered_with_the_form(platform, monkeypatch, how):
    """Asked for a fixed format, LangChain has most models hand it over by calling a tool, and ends on that tool's
    message: "Returning structured response: order_id='4312' late=False". That was the run's answer."""
    harness._langchain(monkeypatch)
    pytest.importorskip("langchain.agents")
    from langchain.agents import create_agent
    from langchain.agents.structured_output import ToolStrategy
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel

    import decimalai.langchain as lc

    class Order(BaseModel):
        order_id: str
        late: bool

    class Model(GenericFakeChatModel):
        def bind_tools(self, tools: Any, **_: Any) -> Any:
            return self

    filled = {"order_id": "4312", "late": False}
    asks = AIMessage("", tool_calls=[{"name": "Order", "args": filled, "id": "c1"}])
    agent = create_agent(Model(messages=iter([asks])), tools=[], response_format=ToolStrategy(Order))
    given, config = {"messages": [("user", ASKED)]}, {"callbacks": [lc.CallbackHandler(agent_name="support")]}
    agent.invoke(given, config=config) if how == "invoke" else list(agent.stream(given, config=config))
    (run,) = platform.runs_of()
    assert (run.user_input_preview, json.loads(run.final_output)) == (ASKED, filled)
    assert run.final_output_preview == run.final_output


def test_agents_adk_runs_side_by_side_know_who_asked(platform, monkeypatch):
    """One server, two customers at once, and the same agent offered as a tool to both."""
    import decimalai.adk as adk

    run = _adk(monkeypatch)
    plugin = adk.DecimalAIPlugin(agent_name="support")
    turns = [threading.Thread(target=run, args=(ASKS, plugin)) for _ in range(4)]
    for turn in turns:
        turn.start()
    for turn in turns:
        turn.join()
    askers = [str(sent.id) for sent in platform.runs_of()]
    assert sorted(sent.parent_trace_id for sent in platform.runs_of("digger")) == sorted(askers) and len(askers) == 4
