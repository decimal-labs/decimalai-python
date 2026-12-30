"""An agent written as a loop on OpenAI's, Anthropic's or Gemini's client: what its run keeps of the tools it ran itself.

Nothing records those tools. The run had the model's calls alone, each tool it asked for "running" for ever, also
when the tool had broken. What a tool gave back is in the loop's next request, so it is read there. The clients and
their instrumentors are the real ones. Only the model is scripted.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List

import pytest

import decimalai
import decimalai._config as cfg
from decimalai.otel import (
    DecimalSpanExporter,
    _AgentNameStamper,
    _tool_results,
    agent_run,
    span_limits,
)
from tests.test_a_run_is_its_own_agents import platform  # noqa: F401 - a fixture

ASKED, ANSWERED = "Where are my orders?", "A1 is on its way."
#: One reply asks for two tools at once, the next for one more, and then the model answers.
SCRIPT: List[Any] = [[("look_up", "A1"), ("look_up", "B2")], [("carrier", "A1")], ANSWERED]
BROKE = "No order B2."
CHAT, RESPONSES, FOLLOWED, CLAUDE = "Chat Completions", "Responses", "Responses, following on", "Anthropic"
APIS = [CHAT, RESPONSES, FOLLOWED, CLAUDE]


def look_up(tool: str, order: str) -> str:
    if order == "B2":
        raise LookupError(BROKE)
    return f"{tool} {order}: fine"


def _watched() -> Any:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider(span_limits=span_limits())
    provider.add_span_processor(_AgentNameStamper())
    provider.add_span_processor(SimpleSpanProcessor(DecimalSpanExporter(agent_name="support")))
    return provider


class Loop:
    """An agent's loop on one of the APIs, against a model that follows a script."""

    def __init__(self, api: str, request: Any) -> None:
        self.api, self.script = api, SCRIPT
        self.name_call: Callable[[int, int], str] = lambda reply, i: f"call_{reply}_{i}"
        self.ran: Callable[[str, str, str], None] = lambda tool, order, call_id: None
        self.history: List[Any] = []
        self.replies = 0
        self.watched_by = _watched()
        name = "anthropic" if api == CLAUDE else "openai"
        library = pytest.importorskip(name)
        instrumentation = pytest.importorskip(f"openinference.instrumentation.{name}")
        instrumentor = getattr(instrumentation, "AnthropicInstrumentor" if api == CLAUDE else "OpenAIInstrumentor")()
        instrumentor.instrument(tracer_provider=self.watched_by)
        request.addfinalizer(instrumentor.uninstrument)
        base = library._base_client
        http = getattr(base, "httpx2", None) or base.httpx
        client = http.Client(transport=http.MockTransport(lambda sent: http.Response(200, json=self._reply())))
        self.client = getattr(library, "Anthropic" if api == CLAUDE else "OpenAI")(
            api_key="x", max_retries=0, timeout=30, http_client=client)

    def _reply(self) -> Dict[str, Any]:
        step, self.replies = self.script[self.replies], self.replies + 1
        text = step if isinstance(step, str) else ""
        calls = [] if text else [(self.name_call(self.replies, i), tool, {"order": order})
                                 for i, (tool, order) in enumerate(step)]
        if self.api == CLAUDE:
            return {"id": "m", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
                    "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
                    "content": [{"type": "text", "text": text or "Let me look."}, *(
                        {"type": "tool_use", "id": id_, "name": tool, "input": args} for id_, tool, args in calls)],
                    "usage": {"input_tokens": 9, "output_tokens": 4}}
        if self.api == CHAT:
            return {"id": "x", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini", "choices": [{
                        "index": 0, "finish_reason": "tool_calls" if calls else "stop",
                        "message": {"role": "assistant", "content": text or None, **({"tool_calls": [
                            {"id": id_, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}
                            for id_, tool, args in calls]} if calls else {})}}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}}
        said = [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text, "annotations": []}]}] if text else []
        return {"id": f"resp_{self.replies}", "object": "response", "created_at": 0, "model": "gpt-5.4-mini",
                "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                "output": said + [{"type": "function_call", "id": f"fc_{id_}", "call_id": id_, "name": tool,
                                   "arguments": json.dumps(args), "status": "completed"} for id_, tool, args in calls],
                "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13,
                          "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}

    def _use(self, call_id: str, tool: str, args: Dict[str, Any]) -> Any:
        """Run one tool as a loop does, and tell the model when it broke."""
        self.ran(tool, args["order"], call_id)
        try:
            text, broke = look_up(tool, args["order"]), False
        except LookupError as error:
            text, broke = str(error) if self.api == CLAUDE else f"Error: {error}", True
        if self.api == CLAUDE:
            return {"type": "tool_result", "tool_use_id": call_id, "content": text, **({"is_error": True} if broke else {})}
        if self.api == CHAT:
            return {"role": "tool", "tool_call_id": call_id, "content": text}
        return {"type": "function_call_output", "call_id": call_id, "output": text}

    def run(self, times: int = 100) -> None:
        """The whole loop as one run, or its first ``times`` requests."""
        with agent_run("support", tracer_provider=self.watched_by):
            self.turn(times)

    def turn(self, times: int = 100) -> None:
        said, before = [*self.history, {"role": "user", "content": ASKED}], None
        for _ in range(times):
            if self.api == CLAUDE:
                reply = self.client.messages.create(model="claude-haiku-5-5", max_tokens=64, messages=said)
                said.append({"role": "assistant", "content": reply.content})
                calls = [(b.id, b.name, b.input) for b in reply.content if b.type == "tool_use"]
                results = [self._use(*call) for call in calls]
                said += [{"role": "user", "content": results}] if results else []
            elif self.api == CHAT:
                reply = self.client.chat.completions.create(model="gpt-5.4-mini", messages=said).choices[0].message
                said.append(reply)
                calls = [(c.id, c.function.name, json.loads(c.function.arguments)) for c in reply.tool_calls or ()]
                said += [self._use(*call) for call in calls]
            else:
                follows = {"previous_response_id": before} if before else {}
                reply = self.client.responses.create(model="gpt-5.4-mini", input=said, **follows)
                calls = [(i.call_id, i.name, json.loads(i.arguments)) for i in reply.output if i.type == "function_call"]
                results = [self._use(*call) for call in calls]
                before = reply.id if self.api == FOLLOWED else None
                said = results if before else [*said, *reply.output, *results]
            if not calls:
                break
        self.history = said


@pytest.fixture(params=APIS)
def loop(request: Any) -> Loop:
    return Loop(request.param, request)


@pytest.fixture
def chat(request: Any) -> Loop:
    return Loop(CHAT, request)


def _tools(run: Any) -> List[Any]:
    return [step for step in run.spans if step.span_type.value == "tool"]


def _asked_for(run: Any) -> List[Any]:
    return [(call.tool_name, call.args["order"], call.status.value, call.result)
            for each in run.llm_calls for call in each.tool_calls]


def test_a_run_has_each_tool_its_loop_ran_once(platform, loop):  # noqa: F811
    loop.run()
    (run,) = platform.runs_of()
    broke = BROKE if loop.api == CLAUDE else f"Error: {BROKE}"
    assert [(step.name, step.input_preview, step.status.value, step.output_preview) for step in _tools(run)] == [
        ("look_up", '{"order": "A1"}', "success", "look_up A1: fine"),
        ("look_up", '{"order": "B2"}', "error", broke),
        ("carrier", '{"order": "A1"}', "success", "carrier A1: fine")]
    assert _asked_for(run) == [("look_up", "A1", "success", "look_up A1: fine"), ("look_up", "B2", "error", broke),
                               ("carrier", "A1", "success", "carrier A1: fine")]
    # A tool that broke and an agent that went on is no failed run.
    assert (run.status.value, run.error_message, run.final_output) == ("success", None, ANSWERED)
    # Each is beside the model's calls, after the one that asked and before the one that was told, and
    # claims no time: nothing measured it.
    order = sorted(run.spans, key=lambda step: step.started_at)
    assert [step.span_type.value for step in order] == ["agent", "llm", "tool", "tool", "llm", "tool", "llm"]
    assert {step.parent_span_id for step in order[1:]} == {order[0].id}
    assert all(step.started_at == step.ended_at for step in _tools(run))


def test_a_tool_nobody_was_told_about_stays_unfinished(platform, loop):  # noqa: F811
    loop.run(times=1)
    (run,) = platform.runs_of()
    assert _tools(run) == []
    assert _asked_for(run) == [("look_up", "A1", "running", None), ("look_up", "B2", "running", None)]


def test_an_earlier_turns_tools_are_not_this_runs(platform, loop):  # noqa: F811
    loop.run()
    loop.script, loop.replies = ["You're welcome."], 0
    if loop.api == FOLLOWED:
        loop.history = []
    loop.run()
    first, second = platform.runs_of()
    assert (len(_tools(first)), len(_tools(second))) == (3, 0)


def test_loading_a_skill_is_no_tool_of_the_agents(platform, loop):  # noqa: F811
    """The run says which skills it loaded, in a place of their own."""
    loop.script = [[("load_skill", "A1"), ("look_up", "A1")], ANSWERED]
    loop.run()
    (run,) = platform.runs_of()
    assert [step.name for step in _tools(run)] == ["look_up"]
    assert [asked[2] for asked in _asked_for(run)] == ["success", "success"]


@pytest.mark.parametrize("numbered", [False, True])
def test_a_gemini_loops_tools_are_on_its_run_too(platform, request, numbered):  # noqa: F811
    """Gemini may give a call no id, and its instrumentor never says what the id was."""
    genai, http = pytest.importorskip("google.genai"), pytest.importorskip("httpx")
    instrumentor = pytest.importorskip("openinference.instrumentation.google_genai").GoogleGenAIInstrumentor()
    from google.genai import types

    watched_by = _watched()
    instrumentor.instrument(tracer_provider=watched_by)
    request.addfinalizer(instrumentor.uninstrument)
    script = iter(SCRIPT)

    def reply(sent: Any) -> Any:
        step = next(script)
        parts = [{"text": step}] if isinstance(step, str) else [
            {"functionCall": {"name": tool, "args": {"order": order}, **({"id": tool + order} if numbered else {})}}
            for tool, order in step]
        return http.Response(200, json={
            "modelVersion": "gemini-3.5-flash",
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13}})

    client = genai.Client(api_key="x", http_options=types.HttpOptions(
        httpx_client=http.Client(transport=http.MockTransport(reply))))
    said = [types.Content(role="user", parts=[types.Part(text=ASKED)])]
    with agent_run("support", tracer_provider=watched_by):
        while True:
            answer = client.models.generate_content(model="gemini-3.5-flash", contents=said)
            if not answer.function_calls:
                break
            results = []
            for call in answer.function_calls:
                try:
                    given = {"result": look_up(call.name, call.args["order"])}
                except LookupError as error:
                    given = {"error": str(error)}
                results.append(types.Part(function_response=types.FunctionResponse(
                    name=call.name, id=call.id, response=given)))
            said += [answer.candidates[0].content, types.Content(role="user", parts=results)]
    (run,) = platform.runs_of()
    assert [(step.name, step.input_preview, step.status.value) for step in _tools(run)] == [
        ("look_up", '{"order": "A1"}', "success"), ("look_up", '{"order": "B2"}', "error"),
        ("carrier", '{"order": "A1"}', "success")]
    assert [asked[2] for asked in _asked_for(run)] == ["success", "error", "success"]


def test_a_server_that_numbers_its_calls_afresh_on_every_reply(platform, chat):  # noqa: F811
    chat.name_call = lambda reply, i: f"call_{i}"
    chat.run()
    (run,) = platform.runs_of()
    assert [step.output_preview for step in _tools(run)] == [
        "look_up A1: fine", f"Error: {BROKE}", "carrier A1: fine"]


@pytest.mark.parametrize("name, attributes", [
    ("execute_tool", lambda tool, call_id: {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool,
                                            "gen_ai.tool.call.id": call_id}),
    ("Look Up", lambda tool, call_id: {"openinference.span.kind": "TOOL"}),
    ("a name of its own", lambda tool, call_id: {"openinference.span.kind": "TOOL"}),
], ids=["by its id", "by its name", "under another name"])
def test_a_tool_something_else_records_is_there_once(platform, loop, name, attributes):  # noqa: F811
    def record(tool: str, order: str, call_id: str) -> None:
        with loop.watched_by.get_tracer("a.framework").start_as_current_span(name, attributes=attributes(tool, call_id)):
            time.sleep(0.001)

    loop.ran = record
    loop.run()
    (run,) = platform.runs_of()
    assert len(_tools(run)) == 3 and all(step.started_at < step.ended_at for step in _tools(run))
    assert "running" not in [asked[2] for asked in _asked_for(run)]
    # Such a step may say no more than that the tool ran.
    assert _tools(run)[0].output_preview == "look_up A1: fine"


def test_a_tool_a_framework_saw_fail_failed(platform, chat):  # noqa: F811
    """CrewAI tells the model "Error executing tool: …", which doesn't read as a failure by itself."""
    from opentelemetry.trace import Status, StatusCode

    def record(tool: str, order: str, call_id: str) -> None:
        with chat.watched_by.get_tracer("a.framework").start_as_current_span(
                tool, attributes={"openinference.span.kind": "TOOL"}) as step:
            if tool == "carrier":
                step.set_status(Status(StatusCode.ERROR, "the van broke down"))

    chat.ran = record
    chat.run()
    (run,) = platform.runs_of()
    assert [asked[2] for asked in _asked_for(run)] == ["success", "error", "error"]


def test_a_tool_the_program_logs_is_there_once_with_the_time_it_says(platform, loop):  # noqa: F811
    def log(tool: str, order: str, call_id: str) -> None:
        if tool == "carrier":
            decimalai.log_tool_call(name="carrier", input={"order": order}, output="by van", latency_ms=1)
        else:
            decimalai.log_tool_call(name="the shop's database", output="1 row")

    loop.ran = log
    loop.run()
    (run,) = platform.runs_of()
    assert sorted((step.name, step.output_preview) for step in _tools(run)) == sorted([
        ("look_up", "look_up A1: fine"), ("look_up", _tools(run)[-1].output_preview), ("carrier", "by van"),
        ("the shop's database", "1 row"), ("the shop's database", "1 row")])
    (carrier,) = [step for step in _tools(run) if step.name == "carrier"]
    assert (carrier.ended_at - carrier.started_at).total_seconds() == pytest.approx(0.001)
    (whole,) = [step for step in run.spans if step.span_type.value == "agent"]
    assert carrier.parent_span_id == whole.id


@pytest.mark.parametrize("off", ["switched off", "without a key"])
def test_logging_a_tool_never_stops_a_program_nothing_is_recorded_for(monkeypatch, off):
    monkeypatch.setattr(cfg, "_config", None)
    if off == "switched off":
        decimalai.init(api_key="dai_sk_test", base_url="http://localhost:8000", enabled=False)
    else:
        for name in ("DECIMAL_API_KEY", "DECIMALAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        assert cfg._keyless()
    decimalai.log_tool_call(name="look_up", output="fine")


def test_a_long_loop_keeps_its_answer_and_its_tokens(platform, loop, monkeypatch):  # noqa: F811
    """OpenTelemetry keeps 128 attributes of a span. Ten tool calls on Claude were enough to lose the end of it."""
    for name in ("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "OTEL_ATTRIBUTE_COUNT_LIMIT"):
        assert name not in __import__("os").environ
    loop.script = [[("look_up", "A1")]] * 40 + [ANSWERED]
    loop.run()
    (run,) = platform.runs_of()
    assert (run.user_input_preview, run.final_output) == (ASKED, ANSWERED)
    assert [(call.input_tokens, call.output_tokens) for call in run.llm_calls] == [(9, 4)] * 41
    assert len(_tools(run)) == 40


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("api", [CHAT, CLAUDE])
def test_a_program_whose_own_provider_cuts_a_long_loop_is_told_what_to_set(
        platform, request, monkeypatch, caplog, api, raised):  # noqa: F811
    """Its limit is not DecimalAI's to change, and OpenTelemetry's own line names no fix."""
    from opentelemetry.sdk.trace import SpanLimits

    import decimalai.skill_router as skill_router

    monkeypatch.setattr(skill_router, "_told_once", set())
    monkeypatch.setitem(globals(), "span_limits", SpanLimits)
    if raised:
        monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "10000")
    for _ in range(2):
        loop = Loop(api, request)
        loop.script = [[("look_up", "A1")]] * 40 + [ANSWERED]
        loop.run()
    said = [line for line in caplog.messages if "OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT=10000" in line]
    if raised:
        assert not said
        assert all(call.input_tokens == 9 for run in platform.runs_of() for call in run.llm_calls)
    else:
        assert len(said) == 1 and "128 fields" in said[0]


def test_every_provider_made_here_keeps_a_long_conversation(monkeypatch):
    import opentelemetry.trace as trace_api
    from opentelemetry.sdk.trace import SpanLimits

    import decimalai.autogen as autogen
    import decimalai.otel as otel
    import decimalai.providers as providers

    made: List[Any] = []
    monkeypatch.setattr(trace_api, "set_tracer_provider", made.append)
    monkeypatch.setattr(trace_api, "get_tracer_provider", lambda: object())
    monkeypatch.setattr(providers, "_pipeline_provider", None)
    monkeypatch.setattr(otel, "_installed_providers", [])
    providers._ensure_pipeline("support")
    autogen.instrument(agent_name="support")
    assert len(made) == 2
    for provider in made:
        assert provider._span_limits.max_span_attributes is None
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "200")
    assert isinstance(span_limits(), SpanLimits) and span_limits().max_span_attributes == 200


@pytest.mark.parametrize("text, failed", [
    ("Error: no such order", True), ("ValueError: bad", True), ("  requests.exceptions.ConnectionError: refused", True),
    ("KeyError('id')", True), ("Traceback (most recent call last):\n  File", True), ("ERROR: down", True),
    ('{"error": "not found"}', True), ("{'error': {'code': 404}}", True),
    ("Shipped on Monday.", False), ("Error codes are listed on page 4.", False), ("Errors: none", False), ("", False),
    ('{"error": null, "rows": 3}', False), ('{"error": "", "rows": 3}', False), ('{"rows": 3}', False),
    ("The log says Error: disk full, and it was fixed.", False),
])
def test_what_reads_as_a_tools_failure(text, failed):
    message = "llm.input_messages.2.message."
    assert _tool_results({f"{message}role": "tool", f"{message}tool_call_id": "c", f"{message}content": text}) == {
        "c": [(text, failed)]}


def test_what_anthropic_was_told_of_a_failure_goes_before_how_it_reads():
    sent = {"messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "a", "content": "Error: a page about errors", "is_error": False},
        {"type": "tool_result", "tool_use_id": "b", "content": [{"type": "text", "text": "gone"}], "is_error": True}]}]}
    message = "llm.input_messages."
    assert _tool_results({
        "input.value": json.dumps(sent),
        f"{message}0.message.role": "user", f"{message}0.message.tool_call_id": "a", f"{message}0.message.content": "Error: a page about errors",
        f"{message}1.message.role": "tool", f"{message}1.message.tool_call_id": "b", f"{message}1.message.content": '[{"type": "text", "text": "gone"}]',
        f"{message}2.message.role": "user", f"{message}2.message.content": "Thanks",
    }) == {"a": [("Error: a page about errors", False)], "b": [("gone", True)]}
