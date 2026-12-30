"""``decimalai.log_tool_call()`` inside a tool that a framework calls.

LangChain, the OpenAI Agents SDK, Google ADK and LlamaIndex tell DecimalAI of each tool they call, so it is
on the run already. The call raised "No active trace" there, and that ended the program.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, List
from unittest.mock import MagicMock

import pytest

import decimalai
import decimalai._config as cfg
import decimalai.skill_router as skill_router
from decimalai._config import DecimalConfig, DecimalConfigError

SAID = "log_tool_call() added nothing here"


@pytest.fixture(autouse=True)
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.register_manifest.return_value = {"manifest_id": "m", "status": "active"}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True))
    monkeypatch.setattr(cfg, "_client", mock)
    monkeypatch.setattr(skill_router, "_told_once", set())
    return mock


def look_up(order: str) -> str:
    """Look an order up."""
    decimalai.log_tool_call(name="look_up", input={"order": order}, output="on its way")
    return "on its way"


async def look_up_later(order: str) -> str:
    """Look an order up, without holding the loop."""
    return await asyncio.to_thread(look_up, order)


def _langchain(tool: Callable[..., Any], **_: Any) -> None:
    pytest.importorskip("langchain")
    from langchain.agents import create_agent
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool as as_tool

    from decimalai.langchain import CallbackHandler

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, *_: Any, **__: Any) -> Any:
            return self

    call = {"name": tool.__name__, "args": {"order": "A1"}, "id": "call_1"}
    agent = create_agent(Scripted(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("done")])),
                         tools=[as_tool(tool)])
    answer = asyncio.run(agent.ainvoke({"messages": [("user", "Where is A1?")]},
                                       {"callbacks": [CallbackHandler(agent_name="support")]}))
    assert answer["messages"][-1].content == "done"


def _agents_sdk(tool: Callable[..., Any], *, recorded: bool = True) -> None:
    agents = pytest.importorskip("agents")
    from agents.testing import ScriptedModel, assistant_message, function_call

    import decimalai.openai_agents as oa

    before = oa._tracing_processor, oa._tracing_processor_added
    oa._tracing_processor = oa.DecimalTracingProcessor("support")
    agents.set_trace_processors([oa._tracing_processor])
    try:
        agent = agents.Agent(name="support", tools=[agents.function_tool(tool, failure_error_function=None)],
                             model=ScriptedModel([[function_call(tool.__name__, {"order": "A1"}, call_id="call_1")],
                                                  [assistant_message("done")]]))
        answer = agents.Runner.run_sync(agent, "Where is A1?",
                                        run_config=agents.RunConfig(tracing_disabled=not recorded))
        assert answer.final_output == "done"
    finally:
        agents.set_trace_processors([])
        oa._tracing_processor, oa._tracing_processor_added = before


def _adk(tool: Callable[..., Any], **_: Any) -> None:
    pytest.importorskip("google.adk")
    from tests.test_adk_plugin import _reply, _scripted_runner, _stream

    runner = _scripted_runner([[_reply(call=(tool.__name__, {"order": "A1"}, "call_1"))], [_reply("done")]],
                              tools=[tool])
    assert "done" in _stream(runner)


FRAMEWORKS = [_langchain, _agents_sdk, _adk]


def _tools(client: MagicMock) -> List[str]:
    cfg._sender.flush()
    (run,) = [call.args[0] for call in client.ingest_trace.call_args_list]
    return [step.name for step in run.spans if step.span_type.value == "tool"]


@pytest.mark.parametrize("tool", [look_up, look_up_later])
@pytest.mark.parametrize("run", FRAMEWORKS)
def test_the_program_goes_on_and_the_tool_is_on_its_run_once(client, caplog, run, tool):
    with caplog.at_level(logging.WARNING, logger="decimalai"):
        run(tool)
    assert _tools(client) == [tool.__name__]
    assert caplog.text.count(SAID) == 1


@pytest.mark.parametrize("run", FRAMEWORKS)
def test_it_is_said_once_in_a_process(client, caplog, run):
    with caplog.at_level(logging.WARNING, logger="decimalai"):
        run(look_up)
        run(look_up)
    assert caplog.text.count(SAID) == 1


def test_a_llamaindex_step_is_a_run_too(caplog, monkeypatch):
    pytest.importorskip("llama_index.core")
    from llama_index_instrumentation.span import active_span_id

    import decimalai.llamaindex as li

    handler = li.DecimalSpanHandler("support")
    handler._spans["step"] = {}
    monkeypatch.setattr(li, "_installed", handler)
    token = active_span_id.set("step")
    try:
        with caplog.at_level(logging.WARNING, logger="decimalai"):
            look_up("A1")
    finally:
        active_span_id.reset(token)
    assert SAID in caplog.text and "LlamaIndex's tools" in caplog.text
    with pytest.raises(DecimalConfigError, match="No active trace"):
        look_up("A1")


def test_a_run_the_program_asked_not_to_record_goes_on_without_a_word(client, caplog):
    with caplog.at_level(logging.WARNING, logger="decimalai"):
        _agents_sdk(look_up, recorded=False)
    assert SAID not in caplog.text
    client.ingest_trace.assert_not_called()


@pytest.mark.parametrize("run", [None, *FRAMEWORKS])
def test_where_no_run_is_open_it_still_raises(run):
    """The tracing docs promise it, also once a run is over."""
    if run is not None:
        run(look_up)
    with pytest.raises(DecimalConfigError, match="No active trace"):
        look_up("A1")
