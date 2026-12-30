"""A provider SDK's own span inside an instrumentor's: the call keeps the instrumentor's content.

anthropic >= 1.15 traces its own API calls. Under ``decimalai.init(anthropic=True)`` each
``messages.create()`` then arrives as two spans: the SDK's ``anthropic.messages.create``
(model, tokens, HTTP; no messages, because its ``content_mode`` defaults to
``metadata_only``) inside OpenInference's ``messages.create`` (the prompt and the
completion). The exporter keeps the innermost LLM span as the call, so that a stacked
instrumentor pair counts once, and so it kept the one with no content: the Claude prod
prober's raw-Anthropic traces (2026-10-20) had no previews and an llm_call with no
rendered input or output.

Attribute sets below are copied verbatim from a run of the prober's snippet with
anthropic 1.15.0, openinference-instrumentation-anthropic 3.0.3 and decimalai 0.21.0 (the
prober's pins), against a local Messages stub. ``tests/conformance/drivers/anthropic.py``
runs the real SDK the same way when the installed anthropic traces itself.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

TRACE = 0x5EED
ROOT, OPENINFERENCE, SDK = 0x914A763E52AE09DB, 0xFD506BFAB1498A2D, 0x2138FF82D54B2149

#: The run boundary, ``providers.agent_run()``.
RUN_ATTRS = {
    "decimal.agent_name": "claude-probe-messages",
    "gen_ai.agent.name": "claude-probe-messages",
    "gen_ai.operation.name": "invoke_agent",
}
#: OpenInference's span: the request and the response, in full.
OPENINFERENCE_ATTRS = {
    "decimal.agent_name": "claude-probe-messages",
    "input.mime_type": "application/json",
    "input.value": ('{"model": "claude-haiku-4-5", "max_tokens": 16, "system": "You are a '
                    'health check.", "messages": [{"role": "user", "content": "[probe '
                    'PROMPT-SENTINEL] Reply: pong"}]}'),
    "llm.finish_reason": "end_turn",
    "llm.input_messages.0.message.content": "You are a health check.",
    "llm.input_messages.0.message.role": "system",
    "llm.input_messages.1.message.content": "[probe PROMPT-SENTINEL] Reply: pong",
    "llm.input_messages.1.message.role": "user",
    "llm.invocation_parameters": '{"max_tokens": 16}',
    "llm.model_name": "claude-haiku-4-5",
    "llm.output_messages.0.message.contents.0.message_content.text": "pong-COMPLETION-SENTINEL",
    "llm.output_messages.0.message.contents.0.message_content.type": "text",
    "llm.output_messages.0.message.role": "assistant",
    "llm.provider": "anthropic",
    "llm.request.model_name": "claude-haiku-4-5",
    "llm.response.model_name": "claude-haiku-4-5",
    "llm.system": "anthropic",
    "llm.token_count.completion": 3,
    "llm.token_count.prompt": 12,
    "llm.token_count.total": 15,
    "openinference.span.kind": "LLM",
    "output.mime_type": "application/json",
    "output.value": ('{"id":"msg_1","content":[{"citations":null,"text":'
                     '"pong-COMPLETION-SENTINEL","type":"text"}],"model":"claude-haiku-4-5",'
                     '"role":"assistant","stop_reason":"end_turn","type":"message","usage":'
                     '{"input_tokens":12,"output_tokens":3}}'),
}
#: The SDK's own span: the call as it went over the wire, without its content.
SDK_ATTRS = {
    "anthropic.message.stop_reason": "end_turn",
    "decimal.agent_name": "claude-probe-messages",
    "gen_ai.operation.name": "chat",
    "gen_ai.provider.name": "anthropic",
    "gen_ai.request.max_tokens": 16,
    "gen_ai.request.model": "claude-haiku-4-5",
    "gen_ai.response.id": "msg_1",
    "gen_ai.response.model": "claude-haiku-4-5",
    "gen_ai.usage.input_tokens": 12,
    "gen_ai.usage.output_tokens": 3,
    "http.request.method": "POST",
    "http.response.status_code": 200,
    "http.route": "/v1/messages",
    "server.address": "127.0.0.1",
    "server.port": 50863,
    "url.full": "http://127.0.0.1:50863/v1/messages",
    "url.path": "/v1/messages",
    "url.scheme": "http",
}


class _Context:
    def __init__(self, span_id):
        self.trace_id, self.span_id, self.trace_flags = TRACE, span_id, 1


class _Status:
    status_code = "OK"


class _Resource:
    attributes = {"service.name": "test-service"}


class _Span:
    def __init__(self, name, span_id, parent_id, attributes):
        self.name = name
        self.context = _Context(span_id)
        self.parent = _Context(parent_id) if parent_id else None
        self.attributes = dict(attributes)
        self.start_time = int(datetime.now(timezone.utc).timestamp() * 1e9)
        self.end_time = self.start_time + 100_000_000
        self.status = _Status()
        self.resource = _Resource()


@pytest.fixture(autouse=True)
def _config():
    import decimalai._config as cfg
    from decimalai._config import DecimalConfig

    cfg._config = DecimalConfig(api_key="dai_sk_test", base_url="http://localhost:8000",
                                enabled=True)
    cfg._client = MagicMock()
    cfg._client.register_manifest.return_value = {"manifest_id": "m", "status": "active"}
    yield


def _assemble(spans):
    from decimalai.otel import DecimalSpanExporter

    result = DecimalSpanExporter(agent_name="test-agent")._assemble_trace(spans)
    assert result is not None
    return result


def _probe_spans(sdk_attrs=SDK_ATTRS, openinference_attrs=OPENINFERENCE_ATTRS):
    return [_Span("anthropic.messages.create", SDK, OPENINFERENCE, sdk_attrs),
            _Span("messages.create", OPENINFERENCE, ROOT, openinference_attrs),
            _Span("agent.run", ROOT, None, RUN_ATTRS)]


def test_the_call_takes_its_content_from_the_instrumentor_span_around_it():
    trace, _model, _tools, prompts = _assemble(_probe_spans())
    (call,) = trace.llm_calls  # one request, not two
    assert call.rendered_input == [
        {"role": "system", "content": "You are a health check."},
        {"role": "user", "content": "[probe PROMPT-SENTINEL] Reply: pong"},
    ]
    assert call.output == {"role": "assistant", "content": "pong-COMPLETION-SENTINEL"}
    assert (call.input_tokens, call.output_tokens) == (12, 3)
    assert trace.user_input_preview == "[probe PROMPT-SENTINEL] Reply: pong"
    assert trace.final_output_preview == "pong-COMPLETION-SENTINEL"
    (llm_span,) = [s for s in trace.spans if s.name == "llm:claude-haiku-4-5"]
    assert "PROMPT-SENTINEL" in llm_span.input_preview
    assert llm_span.output_preview == "pong-COMPLETION-SENTINEL"
    # The manifest's system prompt is read off the call, so it was lost the same way.
    assert prompts.get("system") == "You are a health check."


def test_a_call_with_content_of_its_own_keeps_it():
    # The LiteLLM -> openai pair: both spans carry content, and the call's is the request
    # that went over the wire.
    own = dict(SDK_ATTRS, **{
        "llm.input_messages.0.message.role": "user",
        "llm.input_messages.0.message.content": "the request as sent",
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.content": "the reply as received",
    })
    trace, *_ = _assemble(_probe_spans(sdk_attrs=own))
    (call,) = trace.llm_calls
    assert call.rendered_input == [{"role": "user", "content": "the request as sent"}]
    assert call.output == {"role": "assistant", "content": "the reply as received"}


def test_a_wrapper_around_several_calls_lends_its_content_to_none():
    second = 0x2138FF82D54B2150
    spans = _probe_spans() + [
        _Span("anthropic.messages.create", second, OPENINFERENCE, SDK_ATTRS)]
    trace, *_ = _assemble(spans)
    assert len(trace.llm_calls) == 2
    assert all(c.rendered_input is None and c.output is None for c in trace.llm_calls)


# ── the SDK's call span beside OpenInference's: messages.stream() ─────────────


#: Pydantic AI's span around a model call. The Anthropic SDK's own is inside it.
CHAT_ATTRS = {"gen_ai.operation.name": "chat", "gen_ai.request.model": "claude-haiku-4-5",
              "gen_ai.output.messages": '[{"role": "assistant", "parts": [{"type": "text", "content": "pong"}]}]'}


def _steps(trace):
    names = {step.id: step.name for step in trace.spans}
    return [(step.name, names.get(step.parent_span_id)) for step in trace.spans]


def test_one_call_recorded_twice_is_one_step():
    """The full timeline showed each of Pydantic AI's calls to Claude twice, one inside the other."""
    outer, inner = 0x11, 0x12
    trace = _assemble([
        _Span("anthropic.messages.create", SDK, inner, SDK_ATTRS), _Span("retry", inner, outer, CHAT_ATTRS),
        _Span("chat", outer, ROOT, CHAT_ATTRS), _Span("agent.run", ROOT, None, RUN_ATTRS)])[0]
    assert _steps(trace) == [("llm:claude-haiku-4-5", "agent.run"), ("agent.run", None)]
    assert trace.llm_calls[0].span_id == trace.spans[0].id
    assert (trace.spans[0].output_preview, trace.final_output, trace.llm_calls[0].input_tokens) == ("pong", "pong", 12)


def test_a_step_around_a_call_stays_when_it_says_something_of_its_own():
    called = _Span("anthropic.messages.create", SDK, OPENINFERENCE, SDK_ATTRS)
    root = _Span("agent.run", ROOT, None, RUN_ATTRS)
    # Something else ran in it.
    tool = _Span("execute_tool", 0x13, OPENINFERENCE, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "t"})
    trace = _assemble([called, tool, _Span("chat", OPENINFERENCE, ROOT, CHAT_ATTRS), root])[0]
    assert ("t", "chat") in _steps(trace) and ("llm:claude-haiku-4-5", "chat") in _steps(trace)
    # The model answered, and what was made of the answer failed.
    failed = _Span("chat", OPENINFERENCE, ROOT, CHAT_ATTRS)
    failed.status = type("Failed", (), {"status_code": "ERROR", "description": "not the form asked for"})()
    trace = _assemble([called, failed, root])[0]
    assert ("chat", "agent.run") in _steps(trace)
    assert [step.status.value for step in trace.spans] == ["success", "error", "success"]


class _Scope:
    def __init__(self, name):
        self.name = name


SDK_SCOPE, OPENINFERENCE_SCOPE = "com.anthropic.sdk.python", "openinference.instrumentation.anthropic"


def _scoped(span, scope):
    span.instrumentation_scope = _Scope(scope)
    return span


def _stream_spans(oi_id=OPENINFERENCE, sdk_id=SDK, parent=ROOT, reply="pong-COMPLETION-SENTINEL"):
    """``messages.stream()``: OpenInference's span is current only while ``stream()`` builds the
    stream manager, and the SDK sends the request (opening its own span) on entering it, so the
    two spans of one call are siblings, not nested."""
    oi_attrs = dict(OPENINFERENCE_ATTRS, **{
        "llm.output_messages.0.message.contents.0.message_content.text": reply})
    return [_scoped(_Span("anthropic.messages.create", sdk_id, parent, SDK_ATTRS), SDK_SCOPE),
            _scoped(_Span("messages.stream", oi_id, parent, oi_attrs), OPENINFERENCE_SCOPE)]


@pytest.fixture
def bound(monkeypatch):
    """An exporter on the provider DecimalAI bound OpenInference's Anthropic instrumentor to."""
    import decimalai.providers as providers
    from decimalai.otel import DecimalSpanExporter

    provider = object()
    # Bound and still on there (the binding record itself: tests/test_providers_instrument.py).
    monkeypatch.setattr(providers, "_openinference_bound_to",
                        lambda name, candidate: name == "anthropic" and candidate is provider)
    exporter = DecimalSpanExporter(agent_name="test-agent")
    exporter._provider = provider
    return exporter


def test_a_streamed_call_is_one_call_with_the_instrumentors_content(bound):
    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    trace, *_ = bound._assemble_trace([*_stream_spans(), run])
    (call,) = trace.llm_calls  # one request, not two with doubled tokens
    assert call.output == {"role": "assistant", "content": "pong-COMPLETION-SENTINEL"}
    assert (call.input_tokens, call.output_tokens) == (12, 3)


def test_two_streams_at_once_are_two_calls_each_with_its_own_content(bound):
    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    first = _stream_spans(reply="FIRST")
    second = _stream_spans(oi_id=0xAAA1, sdk_id=0xAAA2, reply="SECOND")
    trace, *_ = bound._assemble_trace([*first, *second, run])
    assert sorted(c.output["content"] for c in trace.llm_calls) == ["FIRST", "SECOND"]


def test_a_stream_outside_a_run_is_not_a_second_trace(bound):
    # No run around it: each span is a root, so each would be a trace of its own.
    (sdk, _oi) = _stream_spans(parent=None)
    assert bound._assemble_trace([sdk]) is None


def test_where_decimalai_did_not_bind_the_instrumentor_the_sdks_span_is_kept():
    # init(otel=True) beside another tool's OpenInference: the SDK's span may be the only record.
    from decimalai.otel import DecimalSpanExporter

    (sdk, _oi) = _stream_spans(parent=None)
    trace, *_ = DecimalSpanExporter(agent_name="test-agent")._assemble_trace([sdk])
    (call,) = trace.llm_calls
    assert (call.input_tokens, call.output_tokens) == (12, 3)


def test_the_tool_runners_own_span_is_kept(bound):
    runner = _scoped(_Span("anthropic.messages.tool_runner", 0xBBB1, None,
                           {"gen_ai.operation.name": "invoke_agent", "gen_ai.request.model": "claude-haiku-4-5"}),
                     SDK_SCOPE)
    trace, *_ = bound._assemble_trace([*_stream_spans(parent=0xBBB1), runner])
    assert [s.name for s in trace.spans if s.name == "anthropic.messages.tool_runner"]
    assert len(trace.llm_calls) == 1


def test_a_plain_request_inside_openinferences_span_keeps_the_merged_record(bound):
    """0.22.0's record of messages.create(): the SDK's model and max_tokens, OpenInference's
    content. Dropping the nested span instead changed every agent's manifest on upgrade."""
    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    sdk = _scoped(_Span("anthropic.messages.create", SDK, OPENINFERENCE, SDK_ATTRS), SDK_SCOPE)
    oi = _scoped(_Span("messages.create", OPENINFERENCE, ROOT, OPENINFERENCE_ATTRS), OPENINFERENCE_SCOPE)
    trace, model, *_ = bound._assemble_trace([sdk, oi, run])
    (call,) = trace.llm_calls
    assert call.output == {"role": "assistant", "content": "pong-COMPLETION-SENTINEL"}
    assert call.max_output_tokens == 16, "the request's max_tokens, from the SDK's span"


def test_what_was_recorded_under_a_dropped_sdk_span_goes_with_it(bound):
    # An HTTP client's span under the SDK's call span: alone it would be a trace of its own.
    (sdk, _oi) = _stream_spans(parent=None)
    http = _scoped(_Span("POST", 0xCCC1, SDK, {"http.request.method": "POST"}), "opentelemetry.instrumentation.httpx")
    assert bound._assemble_trace([http, sdk]) is None


def test_a_trace_with_openinferences_record_drops_the_sdks_sibling_wherever_it_is():
    # Another tool bound the instrumentor (DecimalAI did not): within one trace the two
    # records of a streamed call are still one call.
    from decimalai.otel import DecimalSpanExporter

    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    trace, *_ = DecimalSpanExporter(agent_name="test-agent")._assemble_trace([*_stream_spans(), run])
    (call,) = trace.llm_calls
    assert call.output == {"role": "assistant", "content": "pong-COMPLETION-SENTINEL"}


def test_count_tokens_is_not_a_model_call():
    # The SDK's span of messages.count_tokens() names a model and has no "chat" operation.
    from decimalai.otel import DecimalSpanExporter

    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    count = _scoped(_Span("anthropic.messages.count_tokens", 0xDDD1, ROOT,
                          {"gen_ai.request.model": "claude-haiku-4-5"}), SDK_SCOPE)
    trace, *_ = DecimalSpanExporter(agent_name="test-agent")._assemble_trace([count, run])
    assert trace.llm_calls == []


@pytest.mark.parametrize("usage", [None, 0])
def test_openinference_token_estimates_do_not_invent_generations(usage):
    # Captured with CrewAI 1.15.33, anthropic 2.3.0 and OI Anthropic 3.3.0:
    # count_tokens has a model and an LLM kind, but no gen_ai.operation.name.
    # The missing/zero usage on a REAL generation must not hide that call.
    from decimalai.otel import DecimalSpanExporter

    run = _Span("agent.run", ROOT, None, RUN_ATTRS)
    count = _scoped(_Span("messages.count_tokens", 0xDDD1, ROOT, {
        "llm.provider": "anthropic", "llm.system": "anthropic",
        "llm.model_name": "claude-haiku-4-5",
        "llm.request.model_name": "claude-haiku-4-5",
        "openinference.span.kind": "LLM", "output.value": '{"input_tokens":7}',
        "llm.invocation_parameters": "{}",
    }), "openinference.instrumentation.anthropic")
    attrs = dict(OPENINFERENCE_ATTRS)
    for name in ("llm.token_count.prompt", "llm.token_count.completion", "llm.token_count.total"):
        if usage is None:
            attrs.pop(name, None)
        else:
            attrs[name] = usage
    generation = _scoped(_Span("messages.create", OPENINFERENCE, ROOT, attrs),
                         "openinference.instrumentation.anthropic")

    trace, *_ = DecimalSpanExporter(agent_name="test-agent")._assemble_trace(
        [count, generation, run])

    (call,) = trace.llm_calls
    assert call.output == {"role": "assistant", "content": "pong-COMPLETION-SENTINEL"}
    assert call.input_tokens == usage and call.output_tokens == usage
    (count_span,) = [span for span in trace.spans if span.name == "messages.count_tokens"]
    assert count_span.span_type.value == "other"
    assert '"input_tokens":7' in count_span.output_preview
