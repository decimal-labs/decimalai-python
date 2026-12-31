"""Each framework's own ways for a tool to fail without raising, on its step and on the call that asked for it.

The model is told and goes on, so nothing raises and the run is a success. The tool's step has to say
"error" all the same: that is how anybody finds a tool that breaks. The rest of the ways are in
test_a_run_is_its_own_agents.py.
"""

import asyncio
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

import decimalai._config as cfg
from decimalai._config import DecimalConfig

ARGS = {"order": "A1"}


@pytest.fixture(autouse=True)
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.register_manifest.return_value = {"manifest_id": "m", "status": "active"}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True))
    monkeypatch.setattr(cfg, "_client", mock)
    return mock


def _tools(client: MagicMock) -> Tuple[List[str], List[str]]:
    """The statuses of the run's tool steps, and of the calls that asked for them."""
    cfg._sender.flush()
    (run,) = [call.args[0] for call in client.ingest_trace.call_args_list]
    assert run.status.value == "success"
    return ([step.status.value for step in run.spans if step.span_type.value == "tool"],
            [call.status.value for turn in run.llm_calls for call in turn.tool_calls])


# ── LangChain and LangGraph ────────────────────────────────────────────────────────────────────────


def _langchain_tool(way: str) -> Any:
    from langchain_core.messages import ToolMessage
    from langchain_core.tools import InjectedToolCallId, ToolException, tool
    from langgraph.types import Command
    from typing_extensions import Annotated

    @tool("look_up")
    def look_up(order: str, call_id: Annotated[str, InjectedToolCallId]) -> Any:
        """Look an order up."""
        if way in ("raises", "handled", "handled with words"):
            raise ToolException("no such order")
        said = ToolMessage("no such order", status="success" if way == "fine" else "error", tool_call_id=call_id)
        if way == "command about another call":
            return Command(update={"messages": [said.model_copy(update={"tool_call_id": "older"}),
                                                ToolMessage("on its way", tool_call_id=call_id)]})
        return Command(update={"messages": [said]}) if way == "command" else said

    look_up.handle_tool_error = {"handled": True, "handled with words": "Ask for the order again."}.get(way, False)
    return look_up


@pytest.mark.parametrize("later", [False, True], ids=["invoke", "ainvoke"])
@pytest.mark.parametrize("way, status", [
    ("handled", "error"), ("handled with words", "error"), ("message", "error"), ("command", "error"),
    ("fine", "success"), ("command about another call", "success")])
def test_langchain(client, way, status, later):
    pytest.importorskip("langchain")
    from langchain.agents import create_agent
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    from decimalai._langchain_config import _ASYNC_RUN_LOSES_ITS_CALLS
    from decimalai.langchain import CallbackHandler

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, *_: Any, **__: Any) -> Any:
            return self

    call = {"name": "look_up", "args": ARGS, "id": "call_1"}
    agent = create_agent(Scripted(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("done")])),
                         tools=[_langchain_tool(way)])
    given = {"messages": [("user", "Where is A1?")]}, {"callbacks": [CallbackHandler(agent_name="support")]}
    asyncio.run(agent.ainvoke(*given)) if later else agent.invoke(*given)
    # Below Python 3.11 LangChain reports no model call of an async run, so there is no call to mark.
    assert _tools(client) == ([status], [] if later and _ASYNC_RUN_LOSES_ITS_CALLS else [status])


def test_langgraphs_tool_node_that_catches_the_error(client):
    pytest.importorskip("langgraph.prebuilt")
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    from decimalai.langchain import CallbackHandler

    model = GenericFakeChatModel(messages=iter([
        AIMessage("", tool_calls=[{"name": "look_up", "args": ARGS, "id": "call_1"}]), AIMessage("done")]))
    graph = StateGraph(MessagesState)
    graph.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
    graph.add_node("tools", ToolNode([_langchain_tool("raises")], handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    graph.compile().invoke({"messages": [("user", "Where is A1?")]},
                           {"callbacks": [CallbackHandler(agent_name="support")]})
    assert _tools(client) == (["error"], ["error"])


# ── Google ADK ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("args", [ARGS, {}], ids=["", "without its argument"])
@pytest.mark.parametrize("answer, failed", [
    ({"status": "error", "error_message": "no such order"}, True),
    ({"error": "no such order"}, True),
    ({"error": None, "order": "A1"}, False),
    ({"status": "success", "report": "on its way"}, False),
    ({"status": "error"}, False),  # it may be what the shop says of the order
    ("on its way", False),
])
def test_google_adk(client, answer, failed, args):
    pytest.importorskip("google.adk")
    from tests.test_adk_plugin import _reply, _scripted_runner, _stream

    def look_up(order: str) -> Any:
        """Look an order up."""
        return answer

    assert "done" in _stream(_scripted_runner(
        [[_reply(call=("look_up", args, "call_1"))], [_reply("done")]], tools=[look_up]))
    status = "error" if failed or not args else "success"  # ADK itself answers a call that lacks an argument
    assert _tools(client) == ([status], [status])


def test_google_adks_tool_that_waits_for_a_persons_approval(client):
    """It hasn't run, so it hasn't failed, though ADK's answer for the model is an "error"."""
    pytest.importorskip("google.adk")
    from google.adk.tools import FunctionTool

    from tests.test_adk_plugin import _reply, _scripted_runner, _stream

    def refund(order: str) -> Any:
        """Refund an order."""
        raise AssertionError("nobody approved it")

    _stream(_scripted_runner([[_reply(call=("refund", ARGS, "call_1"))], [_reply("done")]],
                             tools=[FunctionTool(refund, require_confirmation=True)]))
    assert _tools(client) == (["success"], ["success"])


def test_google_adks_mcp_tool():
    pytest.importorskip("google.adk")
    pytest.importorskip("mcp")
    from google.adk.tools.mcp_tool.mcp_tool import McpTool

    from decimalai.adk import _handed_back_an_error

    tool = McpTool.__new__(McpTool)
    said: Dict[str, Any] = {"content": [{"type": "text", "text": "no such order"}]}
    assert _handed_back_an_error(tool, {**said, "isError": True})
    assert not _handed_back_an_error(tool, {**said, "isError": False})


# ── OpenAI Agents SDK ──────────────────────────────────────────────────────────────────────────────


async def _raises(order: str) -> str:
    raise LookupError("no such order")


async def _is_slow(order: str) -> str:
    await asyncio.sleep(5)
    return "on its way"


async def _is_fine(order: str) -> str:
    return "on its way"


@pytest.mark.parametrize("tool, more, args, status", [
    (_raises, {}, ARGS, "error"),
    (_raises, {"failure_error_function": lambda context, error: "Ask for the order again."}, ARGS, "error"),
    (_is_slow, {"timeout": 0.01}, ARGS, "error"),
    (_is_fine, {}, {}, "error"),
    (_is_fine, {"timeout": 5}, ARGS, "success"),
], ids=["raises", "raises, in the program's words", "runs out of time", "lacks an argument", "is fine"])
def test_the_openai_agents_sdk(client, tool, more, args, status):
    agents = pytest.importorskip("agents")
    from agents.testing import ScriptedModel, assistant_message, function_call

    import decimalai.openai_agents as oa

    before = oa._tracing_processor, oa._tracing_processor_added
    oa._tracing_processor = oa.DecimalTracingProcessor("support")
    agents.set_trace_processors([oa._tracing_processor])
    try:
        agent = agents.Agent(
            name="support", tools=[agents.function_tool(tool, name_override="look_up", **more)],
            model=ScriptedModel([[function_call("look_up", args, call_id="call_1")], [assistant_message("done")]]))
        agents.Runner.run_sync(agent, "Where is A1?")
    finally:
        agents.set_trace_processors([])
        oa._tracing_processor, oa._tracing_processor_added = before
    steps, _ = _tools(client)
    assert steps == [status]
