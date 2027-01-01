"""A streamed Claude call that may use a tool is recorded like any other.

With tools, ``ChatAnthropic`` streams each piece as a list of content blocks, not as a string. The
handler joined the pieces as strings when a turn had no words (Claude only asked for the tool). LangChain
printed the error, and a call made outside an agent was never sent.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

pytest.importorskip("langchain_core")

#: What claude-haiku-5-5 streamed for "Where is order A1001?" with one tool (2027-01-01).
_ASKS_FOR_THE_TOOL = [
    {"type": "message_start", "message": {
        "model": "claude-haiku-5-5", "id": "msg_1", "type": "message", "role": "assistant", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 381, "output_tokens": 24}}},
    {"type": "content_block_start", "index": 0, "content_block": {
        "type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "input_json_delta", "partial_json": '{"order_id": "A1001"}'}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
     "usage": {"input_tokens": 381, "output_tokens": 53}},
    {"type": "message_stop"},
]


def test_a_streamed_claude_call_that_only_asks_for_a_tool_is_sent(monkeypatch):
    pytest.importorskip("langchain_anthropic")
    import anthropic
    import httpx2
    from langchain_anthropic import ChatAnthropic

    import decimalai._config as cfg
    from decimalai.langchain import CallbackHandler

    client = MagicMock()
    client.register_manifest.return_value = {}
    monkeypatch.setattr(cfg, "_config", cfg.DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True))
    monkeypatch.setattr(cfg, "_client", client)
    stream = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _ASKS_FOR_THE_TOOL)
    model = ChatAnthropic(model="claude-haiku-5-5", api_key="x")
    model.__dict__["_client"] = anthropic.Anthropic(api_key="x", http_client=httpx2.Client(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=stream))))
    tool = {"name": "lookup_order", "description": "Look up an order.",
            "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}

    list(model.bind_tools([tool]).stream(
        "Where is order A1001?", config={"callbacks": [CallbackHandler(agent_name="support")]}))

    cfg._sender.flush()
    (trace,) = [call.args[0] for call in client.ingest_trace.call_args_list]
    (call,) = trace.llm_calls
    assert (call.input_tokens, call.output_tokens, call.streaming) == (381, 53, True)
    assert [(tc["name"], tc["args"]) for tc in call.output["tool_calls"]] == [("lookup_order", {"order_id": "A1001"})]
    assert call.output["streaming_content"] == ""


def test_the_words_in_claudes_pieces_are_kept():
    """Read only when the model's whole answer isn't there: the pieces are then all there is of it."""
    from decimalai.langchain import CallbackHandler

    handler, root, call = CallbackHandler(agent_name="support", auto_send=False), uuid4(), uuid4()
    handler.on_chain_start({"name": "Agent"}, {"input": "hello"}, run_id=root)
    handler.on_chat_model_start({"name": "ChatAnthropic"}, [[]], run_id=call, parent_run_id=root,
                                invocation_params={"model_name": "claude-haiku-5-5"})
    for piece in ([], [{"type": "text", "text": "Hello there", "index": 0}],
                  [{"type": "text", "text": ", friend!", "index": 0}],
                  [{"type": "input_json_delta", "partial_json": "{}", "index": 1}], ""):
        handler.on_llm_new_token(piece, run_id=call)
    handler.on_llm_end(MagicMock(generations=[], llm_output={}), run_id=call)

    (record,) = handler.build_trace().llm_calls
    assert record.output["streaming_content"] == "Hello there, friend!"
