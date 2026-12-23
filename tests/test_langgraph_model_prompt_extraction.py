"""``chain=`` with LangGraph's ``create_react_agent``: tools, prompt and model, and what the caller passes.

The graph keeps its model and prompt in a closure, and up to 0.31 the CI step found only the
tools there. It reads all three since (``tests/test_a_version_records_the_agent.py``); here:
a model that doesn't say which one it is, and that an explicit argument still wins.
"""

from __future__ import annotations

import pytest

# Skip cleanly if langgraph isn't installed.
langgraph = pytest.importorskip("langgraph", reason="requires `langgraph` (dev extra)")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from decimalai.integrations.langchain_introspect import introspect_chain, read_agent


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class _StubChatModel(BaseChatModel):
    """Minimal chat model that supports bind_tools (shared pattern with the
    other langgraph introspection tests)."""

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def bind_tools(self, tools, **kwargs):
        bound = self.__class__()
        bound._bound_tools = list(tools)
        return bound


def _build_react_agent_with_prompt():
    from langgraph.prebuilt import create_react_agent
    return create_react_agent(
        model=_StubChatModel(),
        tools=[add],
        prompt="You are a helpful math assistant.",
    )


def test_the_prompt_is_read_and_a_nameless_model_is_said_to_be_unknown():
    agent = _build_react_agent_with_prompt()
    tools, prompts, models = introspect_chain(agent)
    assert {t["name"] for t in tools} == {"add"}
    assert prompts == {"system": "You are a helpful math assistant."}
    # A home-made model has no name to record: unknown, not "no model".
    assert models == {}
    assert read_agent(agent).unread == ["model"]
