"""The turns of one chat are runs under one session, so the app can show them as one conversation.

LangGraph calls the chat a ``thread_id``, the OpenAI Agents SDK a ``group_id`` and Google ADK a session.
Up to 0.32 only plain OpenAI and Anthropic runs carried theirs. (Google ADK's: ``test_adk_plugin.py``.)
"""

from __future__ import annotations

import hashlib
from typing import Any, List
from unittest.mock import MagicMock
from uuid import UUID

import pytest

import decimalai._config as cfg
from decimalai import start_trace
from decimalai._config import DecimalConfig
from decimalai._session_ids import session_id_of
from decimalai.schema.trace import RunTrace
from tests.test_send_text import _Wire


@pytest.fixture(autouse=True)
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    mock.register_manifest.return_value = {"manifest_id": "m", "status": "active"}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True))
    monkeypatch.setattr(cfg, "_client", mock)
    return mock


def _sessions(client: MagicMock) -> List[Any]:
    cfg._sender.flush()
    return [call.args[0].session_id for call in client.ingest_trace.call_args_list]


@pytest.mark.parametrize("given, kept", [
    ("ticket-4521", "ticket-4521"), (" spaced ", " spaced "), (4521, "4521"), (0, "0"),
    (UUID(int=7), "00000000-0000-0000-0000-000000000007"), ("a\x00b", "ab"), ("\ud800", "?"),
    (None, None), ("", None), ("  ", None), (True, None), ({"id": 1}, None), ("x" * 255, "x" * 255),
])
def test_what_names_a_conversation(given, kept):
    assert session_id_of(given) == kept


def test_a_long_id_fits_and_stays_its_own():
    """The platform keeps 255 characters. A longer id would cost the run."""
    one, two = session_id_of("x" * 300 + "1"), session_id_of("x" * 300 + "2")
    assert len(one) == len(two) == 255 and one != two
    assert one == session_id_of("x" * 300 + "1")


def test_the_first_that_names_one_wins():
    assert session_id_of(None, "", "thread", "other") == "thread"


# ── LangGraph and LangChain ─────────────────────────────────


def _graph() -> Any:
    pytest.importorskip("langgraph")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, MessagesState, StateGraph

    graph = StateGraph(MessagesState)
    graph.add_node("answer", lambda state: {"messages": [("ai", "hello")]})
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=InMemorySaver())


def _ask(graph: Any, thread: Any, handler: Any) -> None:
    graph.invoke({"messages": [("user", "hi")]},
                 {"configurable": {"thread_id": thread}, "callbacks": [handler]})


def test_a_langgraph_threads_turns_are_one_conversation(client):
    from decimalai.langchain import CallbackHandler

    graph, handler = _graph(), CallbackHandler(agent_name="support")
    for thread in ("ticket-1", "ticket-1", "ticket-2"):
        _ask(graph, thread, handler)
    assert _sessions(client) == ["ticket-1", "ticket-1", "ticket-2"]


def test_a_bare_langchain_model_call_can_name_its_thread(client):
    pytest.importorskip("langchain_core")
    from langchain_core.language_models import FakeListChatModel

    from decimalai.langchain import CallbackHandler

    model = FakeListChatModel(responses=["hello"])
    for config in ({"metadata": {"thread_id": "ticket-1"}}, {}):
        model.invoke("hi", {**config, "callbacks": [CallbackHandler(agent_name="support")]})
    assert _sessions(client) == ["ticket-1", None]


def test_the_session_a_program_set_wins_over_langgraphs(client):
    from decimalai.langchain import CallbackHandler

    _ask(_graph(), "thread", CallbackHandler(agent_name="support", session_id="mine"))
    with start_trace(agent_name="outer", session_id="around", auto_send=False):
        _ask(_graph(), "thread", CallbackHandler(agent_name="support"))
        _ask(_graph(), "thread", CallbackHandler(agent_name="support", session_id="mine"))
    assert _sessions(client) == ["mine", "around", "mine"]


# ── OpenAI Agents SDK ───────────────────────────────────────


def _agents_run(**named: Any) -> None:
    pytest.importorskip("agents")
    from agents.tracing import agent_span, trace

    with trace("support", **named), agent_span("support"):
        pass


def test_an_agents_sdk_groups_runs_are_one_conversation(client):
    pytest.importorskip("agents")
    from agents.tracing import set_trace_processors

    from decimalai.openai_agents import DecimalTracingProcessor

    set_trace_processors([DecimalTracingProcessor()])
    try:
        for group in ({"group_id": "ticket-1"}, {"group_id": "ticket-1"}, {}):
            _agents_run(**group)
        with start_trace(agent_name="outer", session_id="around", auto_send=False):
            _agents_run(group_id="ticket-1")
    finally:
        set_trace_processors([])
    assert _sessions(client) == ["ticket-1", "ticket-1", None, "around"]


# ── init(send_text=False) ───────────────────────────────────

EMAIL = "jo@example.com"
HASHED = hashlib.sha256(EMAIL.encode()).hexdigest()


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    """What leaves the process, when it was asked to send no text."""
    wire = _Wire()
    monkeypatch.setattr(cfg, "_client", wire.client)
    monkeypatch.setattr(cfg, "_config", DecimalConfig(
        api_key="dai_sk_test", base_url=wire.client.base_url, enabled=True, send_text=False))
    return wire


def _sent_sessions(wire: _Wire) -> List[Any]:
    cfg._sender.flush()
    return [body["session_id"] for body in wire.bodies("/api/v1/traces")]


def _on_langgraph(**given: Any) -> None:
    from decimalai.langchain import CallbackHandler

    _ask(_graph(), EMAIL, CallbackHandler(agent_name="support", **given))


def _on_the_agents_sdk() -> None:
    pytest.importorskip("agents")
    from agents.tracing import set_trace_processors

    from decimalai.openai_agents import DecimalTracingProcessor

    set_trace_processors([DecimalTracingProcessor()])
    try:
        _agents_run(group_id=EMAIL)
    finally:
        set_trace_processors([])


def _on_adk() -> None:
    pytest.importorskip("google.adk")
    from tests.test_adk_plugin import _reply, _scripted_runner, _stream

    _stream(_scripted_runner([[_reply("hello")]]), session=EMAIL)


@pytest.mark.parametrize("run", [_on_langgraph, _on_the_agents_sdk, _on_adk])
def test_with_send_text_off_a_frameworks_id_is_sent_as_its_hash(wire, run):
    """People use an email address as the id of a chat."""
    run()
    run()
    assert _sent_sessions(wire) == [HASHED, HASHED]
    assert EMAIL not in wire.everything()


def test_with_send_text_off_the_id_given_to_decimalai_stays(wire):
    _on_langgraph(session_id="mine")
    with start_trace(agent_name="outer", session_id="around", auto_send=False):
        _on_langgraph()
        _on_the_agents_sdk()
        _on_adk()
    with start_trace(agent_name="outer", session_id="around"):
        pass
    assert _sent_sessions(wire) == ["mine", "around", "around", "around", "around"]


def test_an_agents_sdk_run_that_keeps_its_texts_out_hashes_it_too(wire, monkeypatch):
    monkeypatch.setattr(cfg._config, "send_text", True)
    _on_the_agents_sdk()
    monkeypatch.setenv("OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA", "false")
    _on_the_agents_sdk()
    assert _sent_sessions(wire) == [EMAIL, HASHED]


def test_a_batch_hashes_it_too(wire):
    ours, theirs = RunTrace(agent_name="a", session_id=EMAIL), RunTrace(agent_name="a", session_id="mine")
    ours._framework_session_id = True
    wire.client.ingest_traces_batch([ours, theirs])
    assert [body["session_id"] for body in wire.bodies("/api/v1/traces/batch")[0]] == [HASHED, "mine"]
    assert ours.session_id == EMAIL, "in the process it is what it was"
