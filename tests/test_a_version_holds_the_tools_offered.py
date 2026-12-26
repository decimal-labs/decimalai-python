"""An agent that didn't change keeps one version, whichever tools its runs happen to call.

OpenAI, Anthropic, Gemini and Pydantic AI runs reach DecimalAI as OpenTelemetry spans. Up to 0.31 a
version took its tools from the calls a run made, wherever the span's list of offered tools was in a
form nobody read (OpenAI's, Pydantic AI's). So each new process gave an unchanged agent another
version, "tool removed" or "tool added", depending on what its first runs were asked. It takes them
from what the model was offered now, with their descriptions and inputs, so that a changed field shows.

The clients here are the real ones, asked real questions over a stand-in for the model's API. The
same for LangChain: ``tests/test_a_version_records_the_agent.py``.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock

import pytest

httpx2 = pytest.importorskip("httpx2")
pytest.importorskip("opentelemetry.sdk.trace")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

import decimalai._config as cfg  # noqa: E402
import decimalai.otel as otel  # noqa: E402
from decimalai._config import DecimalConfig  # noqa: E402
from decimalai.schema.manifest import MOST_TOOLS  # noqa: E402

ORDER = {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
TOOLS = [
    {"name": "look_up_order", "description": "Look up an order.", "parameters": ORDER},
    {"name": "refund_order", "description": "Refund an order.", "parameters": ORDER},
]


#: What a provider adds to the name of the model it was asked for when it names the build it ran.
BUILD = ""


def _wanted(question: str) -> List[str]:
    return re.findall(r"CALL (\w+)", question)


# ── one agent, written with each client ────────────────────────────────────────────────────────────

def _openai_chat(provider: Any, tools: List[Dict[str, Any]]) -> Callable[[str], None]:
    openai = pytest.importorskip("openai")
    OpenAIInstrumentor = pytest.importorskip("openinference.instrumentation.openai").OpenAIInstrumentor

    def answer(request):
        body = json.loads(request.content)
        names = _wanted(body["messages"][-1]["content"])
        message = {"role": "assistant", "content": None if names else "done", **({"tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": '{"order_id": "1"}'}}
            for i, name in enumerate(names)]} if names else {})}
        return httpx2.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini" + BUILD,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if names else "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    client = openai.OpenAI(api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(answer)))
    _instrument(OpenAIInstrumentor(), provider)
    return lambda question: client.chat.completions.create(
        model="gpt-4o-mini", tools=[{"type": "function", "function": tool} for tool in tools],
        messages=[{"role": "user", "content": question}])


def _openai_responses(provider: Any, tools: List[Dict[str, Any]]) -> Callable[[str], None]:
    openai = pytest.importorskip("openai")
    OpenAIInstrumentor = pytest.importorskip("openinference.instrumentation.openai").OpenAIInstrumentor

    def answer(request):
        names = _wanted(json.loads(request.content)["input"])
        output = [{"type": "function_call", "id": f"fc_{i}", "call_id": f"call_{i}", "name": name,
                   "arguments": '{"order_id": "1"}', "status": "completed"} for i, name in enumerate(names)] or [
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "done", "annotations": []}]}]
        return httpx2.Response(200, json={
            "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-4o-mini" + BUILD, "status": "completed",
            "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}})

    client = openai.OpenAI(api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(answer)))
    _instrument(OpenAIInstrumentor(), provider)
    return lambda question: client.responses.create(
        model="gpt-4o-mini", tools=[{"type": "function", "strict": False, **tool} for tool in tools], input=question)


def _anthropic(provider: Any, tools: List[Dict[str, Any]]) -> Callable[[str], None]:
    anthropic = pytest.importorskip("anthropic")
    AnthropicInstrumentor = pytest.importorskip("openinference.instrumentation.anthropic").AnthropicInstrumentor

    def answer(request):
        names = _wanted(json.loads(request.content)["messages"][-1]["content"])
        content = [{"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": {"order_id": "1"}}
                   for i, name in enumerate(names)] or [{"type": "text", "text": "done"}]
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5" + BUILD, "content": content,
            "stop_reason": "tool_use" if names else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = anthropic.Anthropic(api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(answer)))
    _instrument(AnthropicInstrumentor(), provider)
    return lambda question: client.messages.create(
        model="claude-haiku-5-5", max_tokens=64, messages=[{"role": "user", "content": question}],
        tools=[{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]} for tool in tools])


def _gemini(provider: Any, tools: List[Dict[str, Any]]) -> Callable[[str], None]:
    genai = pytest.importorskip("google.genai")
    httpx = pytest.importorskip("httpx")
    from google.genai import types
    GoogleGenAIInstrumentor = pytest.importorskip("openinference.instrumentation.google_genai").GoogleGenAIInstrumentor

    def answer(request):
        names = _wanted(json.loads(request.content)["contents"][-1]["parts"][0]["text"])
        parts = [{"functionCall": {"name": name, "args": {"order_id": "1"}}} for name in names] or [{"text": "done"}]
        return httpx.Response(200, json={
            "modelVersion": "gemini-3.5-flash" + BUILD,
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}})

    client = genai.Client(api_key="x", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(answer))))
    _instrument(GoogleGenAIInstrumentor(), provider)
    capital = {"type": "OBJECT", "properties": {"order_id": {"type": "STRING"}}, "required": ["order_id"]}
    return lambda question: client.models.generate_content(
        model="gemini-3.5-flash", contents=question, config={"tools": [{"function_declarations": [
            {**tool, "parameters": capital if tool["parameters"] == ORDER else tool["parameters"]} for tool in tools]}]})


def _pydantic_ai(provider: Any, tools: List[Dict[str, Any]]) -> Callable[[str], None]:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent, Tool
    from pydantic_ai.capabilities import Instrumentation
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.instrumented import InstrumentationSettings

    def answer(messages, info):
        parts = [part for message in messages for part in message.parts]
        names = [] if any(isinstance(part, ToolReturnPart) for part in parts) else _wanted(str(parts[-1].content))
        return ModelResponse(parts=[ToolCallPart(name, {"order_id": "1"}) for name in names] or [TextPart("done")])

    agent = Agent(FunctionModel(answer, model_name="gpt-4o-mini"), name="support-agent",
                  capabilities=[Instrumentation(settings=InstrumentationSettings(tracer_provider=provider))],
                  tools=[Tool.from_schema(lambda **given: "shipped", tool["name"], tool["description"], tool["parameters"])
                         for tool in tools])
    return agent.run_sync


CLIENTS = {
    "OpenAI chat": _openai_chat,
    "OpenAI responses": _openai_responses,
    "Anthropic": _anthropic,
    "Gemini": _gemini,
    "Pydantic AI": _pydantic_ai,
}

_INSTRUMENTED: List[Any] = []


def _instrument(instrumentor: Any, provider: Any) -> None:
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    instrumentor.instrument(tracer_provider=provider)
    _INSTRUMENTED.append(instrumentor)


# ── what the platform is sent ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def versions(monkeypatch):
    """Every version registered, in order."""
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url="http://platform.test", enabled=True))
    monkeypatch.setattr(cfg, "_client", MagicMock())
    sent: List[Any] = []
    cfg._client.register_manifest.side_effect = lambda snapshot: sent.append(snapshot) or {"manifest_id": str(len(sent))}
    cfg._client.list_manifests.return_value = {"manifests": []}
    monkeypatch.setattr(otel.DecimalSpanExporter, "_send", lambda self, *trace, **more: None)
    yield sent
    while _INSTRUMENTED:
        _INSTRUMENTED.pop().uninstrument()


def _spans_of(client: str, question: str, tools: List[Dict[str, Any]] = TOOLS) -> List[Any]:
    """The spans one run of the agent leaves, as its instrumentor writes them."""
    kept, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(otel._AgentNameStamper())  # as instrument() does
    provider.add_span_processor(SimpleSpanProcessor(kept))
    ask = CLIENTS[client](provider, tools)
    with provider.get_tracer("app").start_as_current_span("support-agent"):
        ask(question)
    return list(kept.get_finished_spans())


def _process(*runs: List[Any]) -> None:
    """One process of the agent: its runs reach one exporter."""
    exporter = otel.DecimalSpanExporter(agent_name="support-agent")
    for spans in runs:
        exporter._finalize_trace(spans[0].context.trace_id, spans)


def _tools(version: Any) -> Dict[str, Any]:
    return {part.component_name: part.schema_json for part in version.components if part.component_type == "tool"}


@pytest.mark.parametrize("client", CLIENTS)
def test_an_unchanged_agent_keeps_one_version_whatever_its_runs_call(versions, client):
    for question in ("Hello", "CALL look_up_order", "CALL refund_order"):
        _process(_spans_of(client, question))
    assert len(versions) == 3 and len({version.manifest_hash for version in versions}) == 1
    tools = _tools(versions[0])
    assert sorted(tools) == ["look_up_order", "refund_order"]
    assert tools["look_up_order"]["description"] == "Look up an order."
    inputs = tools["look_up_order"]["parameters"]
    assert inputs["type"] == "object" and inputs["required"] == ["order_id"]
    assert inputs["properties"]["order_id"]["type"] == "string"


@pytest.mark.parametrize("client", CLIENTS)
def test_a_renamed_input_is_another_version(versions, client):
    renamed = {"type": "object", "properties": {"order_number": {"type": "string"}}, "required": ["order_number"]}
    _process(_spans_of(client, "Hello"))
    _process(_spans_of(client, "Hello", [{**TOOLS[0], "parameters": renamed}, TOOLS[1]]))
    before, after = (_tools(version) for version in versions)
    assert before["refund_order"] == after["refund_order"]
    assert list(after["look_up_order"]["parameters"]["properties"]) == ["order_number"]


# ── its model ──────────────────────────────────────────────────────────────────────────────────────

def _model(version: Any) -> Any:
    (model,) = [part.schema_json["model"] for part in version.components if part.component_type == "model"]
    return model


@pytest.mark.parametrize("client", CLIENTS)
def test_a_version_names_the_model_the_agent_asks_for(versions, monkeypatch, client):
    """A provider answers with the build it ran: gpt-4o-mini-2024-07-18 for gpt-4o-mini. A pull request's
    check only knows what the agent asks for, and the provider's next build is no change of the agent."""
    for build in ("", "-2026-07-18", "-2026-11-02"):
        monkeypatch.setitem(globals(), "BUILD", build)
        _process(_spans_of(client, "Hello"))
    asked = {"Anthropic": "claude-haiku-5-5", "Gemini": "gemini-3.5-flash"}.get(client, "gpt-4o-mini")
    assert [_model(version) for version in versions] == [asked] * 3
    assert len({version.manifest_hash for version in versions}) == 1


@pytest.mark.parametrize("client", ["OpenAI chat", "OpenAI responses", "Gemini"])
def test_a_run_names_the_build_that_answered(versions, monkeypatch, client):
    runs: List[Any] = []
    monkeypatch.setattr(otel.DecimalSpanExporter, "_send", lambda self, trace, *more, **named: runs.append(trace))
    monkeypatch.setitem(globals(), "BUILD", "-2026-07-18")
    _process(_spans_of(client, "Hello"))
    assert [call.model_name for call in runs[0].llm_calls] == [_model(versions[0]) + "-2026-07-18"]


@pytest.mark.parametrize("attributes, model", [
    ({"llm__model_name": "gpt-4o-2024-08-06"}, "gpt-4o-2024-08-06"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": '{"model": "gpt-4o"}'}, "gpt-4o"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__request__model_name": "gpt-4o"}, "gpt-4o"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "gen_ai__request__model": "gpt-4o"}, "gpt-4o"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": '{"temperature": 0.2}'}, "gpt-4o-2024-08-06"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": '{"model": ["gpt-4o"]}'}, "gpt-4o-2024-08-06"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": '["gpt-4o"]'}, "gpt-4o-2024-08-06"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": '{"model": "gpt-'}, "gpt-4o-2024-08-06"),
    ({"llm__model_name": "gpt-4o-2024-08-06", "llm__invocation_parameters": "__REDACTED__"}, "gpt-4o-2024-08-06"),
], ids=lambda given: "+".join(sorted(given)) if isinstance(given, dict) else given)
def test_the_asked_model_is_read_where_the_span_names_it(versions, attributes, model):
    _process([ROOT, _Span("ChatCompletion", 2, 1, **attributes)])
    assert _model(versions[0]) == model


# ── what isn't the agent's ─────────────────────────────────────────────────────────────────────────

class _Span:
    """A span as its framework writes it, for what no client here does."""

    def __init__(self, name: str, span_id: int, parent: int = 0, **attributes: Any) -> None:
        self.name, self.attributes = name, {key.replace("__", "."): value for key, value in attributes.items()}
        self.context = SimpleNamespace(trace_id=1, span_id=span_id)
        self.parent = SimpleNamespace(trace_id=1, span_id=parent) if parent else None
        self.start_time = self.end_time = 1_766_500_000_000_000_000
        self.status = SimpleNamespace(status_code="OK")
        self.resource = SimpleNamespace(attributes={})


def _call(span_id: int, parent: int, *offered: str) -> _Span:
    definitions = json.dumps([{"type": "function", "name": name} for name in offered])
    return _Span("chat", span_id, parent, gen_ai__operation__name="chat", gen_ai__request__model="gpt-4o-mini",
                 **({"gen_ai__tool__definitions": definitions} if offered else {}))


def _tool_run(span_id: int, parent: int, name: str) -> _Span:
    return _Span(f"execute_tool {name}", span_id, parent, gen_ai__operation__name="execute_tool", gen_ai__tool__name=name)


def _older_exporter(spans: List[Any]) -> None:
    from decimalai.integrations.otel import DecimalSpanExporter

    DecimalSpanExporter(agent_name="support-agent")._export_trace("1", spans, MagicMock())


ROOT = _Span("support-agent", 1)


@pytest.mark.parametrize("export", [_process, _older_exporter])
@pytest.mark.parametrize("spans, tools", [
    ([ROOT, _call(2, 1, "look_up", "refund"), _tool_run(3, 1, "refund")], ["look_up", "refund"]),
    # A sub-agent asked through a tool has a version of its own. This one is reached now and then.
    ([ROOT, _call(2, 1, "look_up", "research"), _tool_run(3, 1, "research"),
      _call(4, 3, "search"), _tool_run(5, 3, "search")], ["look_up", "research"]),
    # DecimalAI's own tool comes and goes with the agent's skills.
    ([ROOT, _call(2, 1, "look_up", "load_skill"), _tool_run(3, 1, "load_skill")], ["look_up"]),
    ([ROOT, _call(2, 1), _tool_run(3, 1, "load_skill")], []),
    # Nothing says what was offered: the calls are all there is to go by.
    ([ROOT, _call(2, 1), _tool_run(3, 1, "refund")], ["refund"]),
    ([ROOT, _Span("chat", 2, 1, gen_ai__request__model="gpt-4o-mini", gen_ai__tool__definitions="[{cut sh"),
      _tool_run(3, 1, "refund")], ["refund"]),
    # A run that is itself a tool, such as an MCP server's: what it asks is its own.
    ([_Span("tools/call", 1, openinference__span__kind="TOOL"), _call(2, 1, "look_up")], ["look_up"]),
], ids=["offered and called", "a sub-agent", "load_skill offered", "load_skill called", "only called", "cut short", "a tool's own run"])
def test_the_tools_of_a_version_are_the_agents_own(versions, export, spans, tools):
    export(spans)
    (version,) = versions
    assert sorted(_tools(version)) == tools


@pytest.mark.parametrize("ran", [
    _tool_run(3, 1, "refund"),
    _Span("refund.run", 3, 1, openinference__span__kind="TOOL", tool__name="refund"),
    _Span("refund", 3, 1, openinference__span__kind="TOOL"),
], ids=["OpenTelemetry", "CrewAI", "no other name"])
def test_a_tools_step_goes_by_the_name_the_version_has(versions, monkeypatch, ran):
    """The platform finds the runs that used a tool by it. A pull request that removed "refund" was told that no
    run had used it, because the steps were called "execute_tool refund"."""
    runs: List[Any] = []
    monkeypatch.setattr(otel.DecimalSpanExporter, "_send", lambda self, trace, **more: runs.append(trace))
    _process([ROOT, _call(2, 1), ran])
    (version,), (run,) = versions, runs
    assert [step.name for step in run.spans if step.span_type == "tool"] == ["refund"] == list(_tools(version))


def test_a_definition_seen_once_stays(versions):
    """A tool described anew for each request would otherwise give a version per request."""
    def described(as_: str) -> List[_Span]:
        definitions = json.dumps([{"type": "function", "name": "look_up", "description": as_}])
        return [ROOT, _Span("chat", 2, 1, gen_ai__request__model="gpt-4o-mini", gen_ai__tool__definitions=definitions)]

    _process(described("Look up an order of Sam's."), described("Look up an order of Kim's."))
    (version,) = versions
    assert _tools(version)["look_up"]["description"] == "Look up an order of Sam's."


def test_tool_names_made_up_for_each_request_do_not_make_an_endless_version(versions):
    """``fetch_4711`` and the like: each new name is a new version, and would hold every name before it."""
    exporter = otel.DecimalSpanExporter(agent_name="support-agent")
    for n in range(MOST_TOOLS + 20):
        exporter._finalize_trace(1, [ROOT, _call(2, 1, f"fetch_{n}")])
    assert len(versions) == len(_tools(versions[-1])) == MOST_TOOLS


def test_an_agent_name_per_customer_does_not_fill_the_memory(versions, monkeypatch):
    monkeypatch.setattr("decimalai.schema.manifest.MOST_AGENTS", 2)
    registry = otel._ManifestRegistry()
    tools = {"offered": {"look_up": {"name": "look_up"}}, "called": {}}
    for customer in ("ann", "bob", "ann", "cem", "ann", "bob"):
        registry.manifest_id_for(customer, tools=tools)
    assert list(registry._by_agent) == ["ann", "bob"]  # the two seen last
    assert [version.agent_name for version in versions] == ["ann", "bob", "cem", "bob"]  # a forgotten one starts afresh
    with pytest.raises(RuntimeError, match="'cem' that a trace waited for is forgotten"):
        registry.reregister_refused("cem")


def test_an_agent_with_more_tools_than_that_is_recorded_whole(versions):
    many = [f"tool_{n}" for n in range(MOST_TOOLS + 20)]
    _process([ROOT, _call(2, 1, *many)], [ROOT, _call(2, 1, *many)])
    (version,) = versions
    assert sorted(_tools(version)) == sorted(many)
