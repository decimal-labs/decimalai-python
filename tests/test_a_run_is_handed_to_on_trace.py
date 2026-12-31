"""``instrument(on_trace=fn)`` gives ``fn`` each finished run, so a program can score the run it just made.

That the copy is the run that is sent, and that a run made inside ``start_trace()`` is linked to it, is graded for
every framework in tests/conformance (C15, C16). Here: what the order of a program's calls does to it.
"""

from __future__ import annotations

from typing import Any, List
from unittest.mock import MagicMock

import pytest

import decimalai._config as cfg
from decimalai._config import DecimalConfig


@pytest.fixture(autouse=True)
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.register_manifest.return_value = {"manifest_id": "m", "status": "active"}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True))
    monkeypatch.setattr(cfg, "_client", mock)
    return mock


def test_opentelemetry_also_for_a_provider_an_earlier_call_made(client, monkeypatch):
    """OpenTelemetry keeps a program's first provider, so ``init(otel=True)`` first would have hidden the function."""
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry import trace as trace_api

    import decimalai.otel as otel

    monkeypatch.setattr(trace_api, "set_tracer_provider", lambda provider: None)  # it would stay for the next tests
    monkeypatch.setattr(otel, "_on_trace", None)
    seen: List[Any] = []
    first = otel.instrument(agent_name="support")
    otel.instrument(agent_name="support", on_trace=seen.append)
    otel.instrument(agent_name="support")  # says nothing of it, so it stays
    with first.get_tracer("shop").start_as_current_span("invoke_agent support") as run:
        run.set_attribute("gen_ai.operation.name", "invoke_agent")
    first.force_flush()
    cfg._sender.flush()
    (sent,) = [call.args[0] for call in client.ingest_trace.call_args_list]
    assert [run.id for run in seen] == [sent.id]


def test_the_agents_sdk_keeps_the_function_a_later_call_does_not_name(client):
    agents = pytest.importorskip("agents")
    from agents.testing import ScriptedModel, assistant_message

    import decimalai.openai_agents as oa

    before = oa._tracing_processor, oa._tracing_processor_added
    seen: List[Any] = []
    try:
        oa.instrument(agent_name="support", exclusive=True, on_trace=seen.append)
        oa.instrument(agent_name="support")
        agents.Runner.run_sync(agents.Agent(name="support", model=ScriptedModel([[assistant_message("done")]])), "Hi")
        cfg._sender.flush()
        (sent,) = [call.args[0] for call in client.ingest_trace.call_args_list]
        assert [run.id for run in seen] == [sent.id]
    finally:
        agents.set_trace_processors([])
        oa._tracing_processor, oa._tracing_processor_added = before
