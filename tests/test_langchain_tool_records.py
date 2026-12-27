"""Every ToolCallRecord was dropped from a LangGraph / `create_agent` trace.

A tool record only reaches the wire through `LlmCallRecord.tool_calls`, and the only rule for
attaching one was `tool_span.parent_span_id == llm_call.span_id`. In a graph the model runs under
the `agent` node and the tool under a sibling `tools` node, so that equality never held.

(This file also held the skill loader's honesty tests: it stamped a routing decision onto LCEL
runs it had injected nothing into. The loader is gone since 0.25.)
"""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage


class NamedFakeChat(FakeListChatModel):
    model_name: str = "fake-model-1"

    @property
    def _identifying_params(self):
        return {"model_name": self.model_name, "temperature": 0.0}


@pytest.fixture(autouse=True)
def reset_sdk_state(monkeypatch):
    import decimalai._config as cfg
    import decimalai.langchain as lc_mod
    from decimalai._config import DecimalConfig
    from decimalai.schema.manifest import ManifestTracker

    cfg._config = DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True,
    )
    cfg._client = MagicMock()
    cfg._client.register_manifest.return_value = {}
    cfg._client.list_manifests.return_value = {"manifests": []}
    cfg._sender._pending = []
    monkeypatch.setattr(lc_mod, "_manifest_id", None)
    monkeypatch.setattr(lc_mod, "_manifest_tracker", ManifestTracker())
    monkeypatch.setattr(lc_mod, "_skill_router_singleton", None)
    yield
    cfg._config = None
    cfg._client = None


def _llm_response(*tool_names):
    """A minimal LLMResult stand-in carrying an assistant tool-call message."""
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {"i": i}, "id": f"call_{i}"}
            for i, name in enumerate(tool_names)
        ],
    )
    generation = type("Gen", (), {"text": "", "message": message})()
    return type("Res", (), {"generations": [[generation]], "llm_output": {}})()


class TestToolRecordsSurviveAGraph:
    def _drive_graph(self, handler, tool_names):
        """Replay the callback shape a LangGraph agent emits.

        The model runs under the `agent` node; the tools run under a
        SEPARATE `tools` node, which is exactly why parent-matching failed.
        """
        root, agent_node, llm_run, tools_node = (uuid4() for _ in range(4))
        handler.on_chain_start({"name": "LangGraph"}, {"messages": []}, run_id=root)
        handler.on_chain_start(
            {"name": "agent"}, {"messages": []}, run_id=agent_node, parent_run_id=root
        )
        handler.on_chat_model_start(
            {"name": "ChatOpenAI"}, [[]], run_id=llm_run, parent_run_id=agent_node,
            invocation_params={"model_name": "gpt-4o-mini"},
        )
        handler.on_llm_end(_llm_response(*tool_names), run_id=llm_run,
                           parent_run_id=agent_node)
        handler.on_chain_end({}, run_id=agent_node, parent_run_id=root)
        handler.on_chain_start({"name": "tools"}, {}, run_id=tools_node,
                               parent_run_id=root)
        for name in tool_names:
            tool_run = uuid4()
            handler.on_tool_start({"name": name}, '{"i": 0}', run_id=tool_run,
                                  parent_run_id=tools_node)
            handler.on_tool_end(f"{name}-result", run_id=tool_run,
                                parent_run_id=tools_node)
        handler.on_chain_end({}, run_id=tools_node, parent_run_id=root)
        handler.on_chain_end({"messages": []}, run_id=root, parent_run_id=None)

    def test_graph_tool_call_reaches_the_model_turn_that_asked_for_it(self):
        from decimalai.langchain import CallbackHandler

        handler = CallbackHandler(agent_name="graph-agent", auto_send=False)
        self._drive_graph(handler, ["get_weather"])
        trace = handler.build_trace()

        attached = [tc for call in trace.llm_calls for tc in call.tool_calls]
        assert len(attached) == 1, (
            "the tool record was dropped — a ToolCallRecord only reaches the "
            "platform through LlmCallRecord.tool_calls"
        )
        assert attached[0].tool_name == "get_weather"
        assert attached[0].result == "get_weather-result"

    def test_parallel_tool_calls_each_get_their_own_record(self):
        from decimalai.langchain import CallbackHandler

        handler = CallbackHandler(agent_name="graph-agent", auto_send=False)
        self._drive_graph(handler, ["get_weather", "get_time"])
        trace = handler.build_trace()

        attached = [tc for call in trace.llm_calls for tc in call.tool_calls]
        assert sorted(tc.tool_name for tc in attached) == ["get_time", "get_weather"]

    def test_flat_parent_match_still_wins(self):
        """The exact-parent rule keeps working for a flat agent."""
        from decimalai.langchain import CallbackHandler

        handler = CallbackHandler(agent_name="flat-agent", auto_send=False)
        root, llm_run, tool_run = (uuid4() for _ in range(3))
        handler.on_chain_start({"name": "AgentExecutor"}, {"input": "x"}, run_id=root)
        handler.on_chat_model_start(
            {"name": "ChatOpenAI"}, [[]], run_id=llm_run, parent_run_id=root,
            invocation_params={"model_name": "gpt-4o-mini"},
        )
        handler.on_llm_end(_llm_response("search"), run_id=llm_run, parent_run_id=root)
        handler.on_tool_start({"name": "search"}, "q", run_id=tool_run,
                              parent_run_id=root)
        handler.on_tool_end("hits", run_id=tool_run, parent_run_id=root)
        trace = handler.build_trace()

        attached = [tc for call in trace.llm_calls for tc in call.tool_calls]
        assert [tc.tool_name for tc in attached] == ["search"]


class TestWhatAToolWasGiven:
    """LangChain tells a callback the inputs twice: as their Python text, and by name."""

    @staticmethod
    def _recorded(given, **more):
        from decimalai.langchain import CallbackHandler

        handler = CallbackHandler(agent_name="support", auto_send=False)
        root, model, tool = uuid4(), uuid4(), uuid4()
        handler.on_chain_start({"name": "agent"}, {"input": "x"}, run_id=root)
        handler.on_chat_model_start({"name": "ChatOpenAI"}, [[]], run_id=model, parent_run_id=root)
        handler.on_llm_end(_llm_response("search"), run_id=model, parent_run_id=root)
        handler.on_tool_start({"name": "search"}, str(given), run_id=tool, parent_run_id=root, **more)
        handler.on_tool_end("hits", run_id=tool, parent_run_id=root)
        ((call,),) = [each.tool_calls for each in handler.build_trace().llm_calls]
        return call.model_dump(mode="json")["args"]

    def test_inputs_are_kept_by_name(self):
        given = {"order_id": "4312", "fields": ["state"], "deep": {"n": 1, "none": None}}
        recorded = self._recorded(given, inputs=given)
        assert recorded == given

    def test_an_old_style_tool_has_one_text(self):
        assert self._recorded("where is 4312", inputs=None) == {"input": "where is 4312"}
        assert self._recorded("where is 4312") == {"input": "where is 4312"}

    def test_what_has_no_json_form_costs_neither_the_run_nor_the_other_inputs(self):
        itself = {}
        itself["me"] = itself
        assert self._recorded(None, inputs={"when": uuid4, "n": 3, "far": float("inf")}) == {
            "when": str(uuid4), "n": 3, "far": "Infinity"}
        assert self._recorded("text", inputs=itself) == {"input": "text"}
        assert self._recorded("text", inputs={("a", "pair"): 1}) == {"input": "text"}

    def test_later_changes_to_the_inputs_are_not_recorded(self):
        given = {"fields": ["state"]}
        from decimalai.langchain import _tool_inputs

        recorded = _tool_inputs("", given)
        given["fields"].append("eta")
        assert recorded == {"fields": ["state"]}


def test_a_turn_of_blocks_says_its_words_and_asks_for_its_tools():
    """Claude's own shape: a turn that asked for a tool "said" its blocks, as Python text, in its reply and in every later request."""
    from langchain_core.messages import HumanMessage, ToolMessage

    from decimalai.langchain import CallbackHandler

    look = {"name": "look_up", "args": {"order_id": "4312"}, "id": "toolu_1"}
    block = {"type": "tool_use", "id": "toolu_1", "name": "look_up", "input": {"order_id": "4312"}}
    silent = AIMessage(content=[{"type": "thinking", "thinking": "Hm.", "signature": "s"}, block], tool_calls=[look])
    spoken = AIMessage(content=[{"type": "text", "text": "Let me look."}, block], tool_calls=[look])
    call = {"id": "toolu_1", "type": "function", "function": {"name": "look_up", "arguments": '{"order_id": "4312"}'}}
    for turn, words in ((silent, ""), (spoken, "Let me look.")):
        handler = CallbackHandler(agent_name="support", auto_send=False)
        root, first, second = uuid4(), uuid4(), uuid4()
        handler.on_chain_start({"name": "agent"}, {"input": "x"}, run_id=root)
        handler.on_chat_model_start({"name": "ChatAnthropic"}, [[HumanMessage("Where is it?")]], run_id=first, parent_run_id=root)
        reply = MagicMock(llm_output={}, generations=[[MagicMock(message=turn, text=words, generation_info={})]])
        handler.on_llm_end(reply, run_id=first, parent_run_id=root)
        given = [HumanMessage("Where is it?"), turn, ToolMessage([{"type": "text", "text": "Shipped."}], tool_call_id="toolu_1")]
        handler.on_chat_model_start({"name": "ChatAnthropic"}, [given], run_id=second, parent_run_id=root)
        asked, then = handler.build_trace().llm_calls
        assert asked.output["content"] == words
        assert then.rendered_input[1:] == [{"role": "assistant", "content": words, "tool_calls": [call]},
                                           {"role": "tool", "content": "Shipped.", "tool_call_id": "toolu_1"}]
