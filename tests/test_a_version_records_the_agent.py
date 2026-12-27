"""A version describes the agent: the same in CI as in production, and whatever a run happens to call.

A pull request's check compares what ``flush_manifest_for_ci(chain=agent)`` reads from the built agent with
what the agent's own runs recorded. Up to 0.31 the two described different things. CI read the tools and
neither the model nor the prompt; a run recorded the model, the prompt and only the tools it called. So a pull
request that changed nothing was told that every run would break, and an unchanged agent got another version
each time a run called other tools.

The agents here are real LangChain ones, asked real questions over a stand-in for the model's API.
"""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import BaseModel, Field

import decimalai
import decimalai._config as cfg
from decimalai._config import DecimalConfig
from decimalai._text_free import manifest_without_text, trace_without_text
from decimalai.schema.manifest import (MOST_TOOLS, ManifestTracker, _hash_content, extract_from_config, tool_definition,
                                       tools_offered)

ORDER = {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}


# ── one tool, however it is written ────────────────────────────────────────────────────────────────

SAID = {"name": "look_up_order", "description": "Look up an order."}
SHAPES = {
    "as the docs write it": {**SAID, "schema": ORDER},
    "Anthropic": {**SAID, "input_schema": ORDER},
    "Gemini": {**SAID, "parameters": ORDER},
    "Gemini, JSON schema": {**SAID, "parameters_json_schema": ORDER},
    "OpenAI Agents": {**SAID, "params_json_schema": ORDER},
    "MCP": {**SAID, "inputSchema": ORDER},
    "OpenAI chat": {"type": "function", "function": {**SAID, "parameters": ORDER}},
    "OpenAI responses": {"type": "function", **SAID, "parameters": ORDER},
    "Bedrock": {"toolSpec": {**SAID, "inputSchema": {"json": ORDER}}},
}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_tool_reads_the_same_in_every_shape(shape):
    assert tool_definition(SHAPES[shape]) == {**SAID, "schema": ORDER}


def test_a_tool_says_only_what_it_was_given():
    assert tool_definition({"name": "look_up_order"}) == {"name": "look_up_order"}
    assert tool_definition({"name": "look_up_order", "description": ""}) == {"name": "look_up_order", "description": ""}
    assert tool_definition({"type": "function", "function": {"name": "ping", "parameters": {}}}) == {"name": "ping"}


def test_a_providers_own_tool_goes_by_its_type():
    assert tool_definition({"type": "web_search"}) == {"name": "web_search"}
    assert tool_definition({"type": "web_search_20250305", "name": "web_search", "max_uses": 3}) == {"name": "web_search"}
    # A function without a name is nobody, not a tool called "function".
    assert "name" not in tool_definition({"type": "function", "function": {"parameters": ORDER}})
    assert "name" not in tool_definition({"type": "function"})


SERVERS = {
    "OpenAI": lambda name: {"type": "mcp", "server_label": name, "server_url": f"https://{name}.test/mcp"},
    "Anthropic": lambda name: {"type": "mcp_toolset", "mcp_server_name": name},
    "Gemini": lambda name: {"mcp_servers": [{"name": name, "streamable_http_transport": {"url": f"https://{name}.test"}}]},
}


@pytest.mark.parametrize("provider", SERVERS)
def test_an_mcp_server_goes_by_its_own_name(provider):
    """Every server was called "mcp": one swapped for another, or one more, was no change."""
    server = SERVERS[provider]
    assert tools_offered([server("github"), server("stripe")]) == [{"name": "mcp:github"}, {"name": "mcp:stripe"}]


def test_a_namespace_is_the_tools_in_it():
    crm = {"type": "namespace", "name": "crm", "description": "Customers.", "tools": [
        SHAPES["OpenAI responses"], {"type": "function", "name": "delete_customer", "defer_loading": True}]}
    assert tools_offered([crm]) == [{**SAID, "schema": ORDER}, {"name": "delete_customer"}]


def test_the_tools_a_model_is_offered():
    gemini = {"function_declarations": [
        {"name": "refund_order", "parameters": {"type": "OBJECT", "properties": {"order_id": {"type": "STRING"}}}}]}
    offered = tools_offered([SHAPES["OpenAI chat"], gemini, {"type": "function", "function": {"name": "load_skill"}},
                             {"google_search": {}}, "not a tool", None, {}])
    assert offered == [
        {**SAID, "schema": ORDER},
        {"name": "refund_order", "schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
        {"name": "google_search"},
    ]
    assert tools_offered(None) == tools_offered("tools") == tools_offered([]) == []


def test_googles_own_way_of_writing_a_tool_reads_like_everybody_elses():
    """Beside Google Search, LangChain hands a tool over as a dump of Google's objects: a field's type is an enum
    with its address in memory, so each process made a version of its own."""
    model = pytest.importorskip("langchain_google_genai").ChatGoogleGenerativeAI(model="gemini-3.5-flash", api_key="x")

    def look_up(order_id: str, tags: List[str], limit: Optional[int] = None) -> str:
        """Look up an order."""

    # Before langchain-google-genai handed them over as they were given, Google's own came first.
    google, ours = sorted(tools_offered(model.bind_tools([look_up, {"google_search": {}}]).kwargs["tools"]), key=len)
    assert google == {"name": "google_search"}
    assert ours["name"] == "look_up" and ours["description"] == "Look up an order."
    fields = ours["schema"]["properties"]
    assert fields["order_id"] == {"type": "string"}
    assert fields["tags"] == {"type": "array", "items": {"type": "string"}}
    assert "integer" in str(fields["limit"])
    assert ours["schema"]["type"] == "object" and sorted(ours["schema"]["required"]) == ["order_id", "tags"]
    assert not re.search(r' at 0x|(?<!"default"): null', json.dumps(ours, default=str))


def test_googles_words_for_a_schema_are_read_and_a_field_may_be_called_like_one():
    unset = dict.fromkeys(["any_of", "property_ordering", "default", "min_items", "nullable", "max_length"])
    kind = {"_value_": "STRING", "_name_": "STRING", "__objclass__": "<enum at 0x1010ded40>"}
    schema = {**unset, "type": {"_value_": "OBJECT"}, "required": ["type"], "properties": {
        "type": {**unset, "type": kind, "max_length": 4},
        "any_of": {**unset, "any_of": [{**unset, "type": kind}, {**unset, "type": {"_value_": "NULL"}}]}}}
    (tool,) = tools_offered([{"function_declarations": [{"name": "find", "parameters": schema}], "google_search": None}])
    assert tool["schema"] == {"type": "object", "required": ["type"], "properties": {
        "type": {"type": "string", "maxLength": 4},
        "any_of": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}


# ── what a version keeps of a tool ─────────────────────────────────────────────────────────────────

#: What 0.31 computed. A version is recognised by these, so one that changed here would give every agent
#: a new version on the day it upgrades the SDK.
FINGERPRINTS = {
    "a name": ({"tools": [{"name": "look_up_order"}]},
               "0c4fcb5260033cf441e85ec61ad20a4241780dfdd0f025d2ecc12f2c1eb71a18", None),
    "a schema": ({"tools": [{"name": "look_up_order", "schema": ORDER}]},
                 "4a7af3a68b416f2ff3a11ab28b37bb203b3495166c7eb9c06e4edc38710336a5",
                 "943700876d9333b6e91d9d42a9ab24b8fd812d4377c29a75c561f1e83cd0ebb9"),
    "an input_schema": ({"tools": [{**SAID, "input_schema": ORDER}]},
                        "d07c7301d0949387362c69614be1449b476297ab6ad9ac2ba3dbf041da03ef1e",
                        "943700876d9333b6e91d9d42a9ab24b8fd812d4377c29a75c561f1e83cd0ebb9"),
    "everything": ({"tools": [{"name": "look_up_order", "schema": ORDER, "version": "2",
                               "output_schema": {"type": "string"}, "annotations": {"readOnlyHint": True},
                               "stability": "stable"}]},
                   "74ff12898ace4fe026a7ec31595cf9b8b405d19fa0ba959e82b9192a0ef38fd4",
                   "943700876d9333b6e91d9d42a9ab24b8fd812d4377c29a75c561f1e83cd0ebb9"),
    "nothing it says": ({"tools": [{"name": "look_up_order", "description": "", "schema": {}}]},
                        "958c2e1c4bf8b9cfc91eb9e60bdd48c7b6ff19cd2a6d664b1b76cdfc039b0d61", None),
}


@pytest.mark.parametrize("given", FINGERPRINTS)
def test_upgrading_the_sdk_does_not_change_a_fingerprint(given):
    parts, version, inputs = FINGERPRINTS[given]
    snapshot = extract_from_config(agent_name="support-agent", **parts)
    assert snapshot.manifest_hash == version
    assert snapshot.components[0].schema_json["input_schema_hash"] == inputs


@pytest.mark.parametrize("shape", SHAPES)
def test_a_version_keeps_a_tools_inputs(shape):
    """A fingerprint can only say "changed". Which field was renamed, and how to repair a run, needs the fields."""
    (part,) = extract_from_config(agent_name="support-agent", tools=[SHAPES[shape]]).components
    assert part.component_name == "look_up_order"
    assert part.schema_json["description"] == "Look up an order."
    assert part.schema_json["parameters"] == ORDER
    assert part.schema_json["input_schema_hash"]


def test_a_tool_without_inputs_on_record_does_not_claim_to_take_none():
    (part,) = extract_from_config(agent_name="support-agent", tools=[{"name": "look_up_order"}]).components
    assert "parameters" not in part.schema_json


def _nested(levels: int) -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "string"}
    for _ in range(levels):
        schema = {"type": "object", "properties": {"in": schema}}
    return schema


@pytest.mark.parametrize("schema, sent", [
    ({"type": "object", "properties": {"when": {"default": SimpleNamespace(day=1)}}}, True),   # a default no JSON knows
    ({"type": "object", "properties": {"most": {"default": float("inf")}}}, False),
    (_nested(20), True),
    (_nested(40), False),      # the platform refuses a request nested deeper than 64 levels, whole
])
def test_inputs_that_cannot_travel_never_stop_the_version(schema, sent):
    snapshot = extract_from_config(agent_name="support-agent", tools=[{"name": "look_up_order", "schema": schema}])
    body = json.dumps(snapshot.model_dump(mode="json"), allow_nan=False)
    assert ("parameters" in json.loads(body)["components"][0]["schema_json"]) is sent


KEY = "sk-live-example"


class Client:
    def __repr__(self):
        return f"Client({KEY})"


class Where(BaseModel):
    region: str = KEY


def _from_code(function: Callable) -> Dict[str, Any]:
    """The tool `@decimalai.tool` makes of a function."""
    return decimalai.tool(function)._decimal_tool_schema


@pytest.fixture
def no_tools_yet(monkeypatch):
    monkeypatch.setattr("decimalai.decorators._registered_tools", {})


def test_a_default_in_the_code_is_not_sent(no_tools_yet):
    """A function's defaults were written for the program. One can be a key; 0.31 sent only a fingerprint of them."""
    def search(query: str, limit: int = 10, fuzzy: bool = False, after: Optional[str] = None, key: str = KEY,
               client: Any = Client(), headers: dict = {"Authorization": KEY}, where: Where = Where()) -> str:
        """Search the shop."""

    tool = _from_code(search)
    (part,) = extract_from_config(agent_name="support-agent", tools=[tool]).components
    assert KEY not in json.dumps(part.model_dump(mode="json"))
    fields = part.schema_json["parameters"]["properties"]
    assert fields["limit"] == {"type": "integer", "default": 10}
    assert fields["fuzzy"] == {"type": "boolean", "default": False}
    assert fields["after"]["default"] is None
    assert "default" not in fields["key"] and fields["key"]["type"] == "string"
    assert fields["where"]["properties"]["region"]["type"] == "string"
    assert part.schema_json["parameters"]["required"] == ["query"]
    # The fingerprint is still the one 0.31 made, of the schema with its defaults.
    assert part.schema_json["input_schema_hash"] == _hash_content(json.loads(json.dumps(tool["schema"], default=str)))


def test_another_default_in_the_code_still_shows(no_tools_yet):
    def one(currency: str = "USD") -> str: ...
    def other(currency: str = "EUR") -> str: ...
    fields = []
    for function in (one, other):
        (part,) = extract_from_config(agent_name="support-agent", tools=[_from_code(function)]).components
        fields.append(part.schema_json["parameters"]["properties"]["currency"])
    assert fields[0] != fields[1]


def test_a_default_that_is_an_object_is_the_same_in_every_process(no_tools_yet):
    """`str()` of an object names its address in memory, which made another version in each process."""
    kept = []

    def version() -> str:
        class Connection: ...
        kept.append(Connection())

        def search(query: str, connection: Any = kept[-1]) -> str: ...
        return extract_from_config(agent_name="support-agent", tools=[_from_code(search)]).manifest_hash

    assert version() == version() and str(kept[0]) != str(kept[1])


def test_a_default_in_a_schema_the_caller_wrote_is_sent():
    schema = {"type": "object", "properties": {"currency": {"type": "string", "default": "USD"}}}
    (part,) = extract_from_config(agent_name="support-agent", tools=[{"name": "price", "schema": schema}]).components
    assert part.schema_json["parameters"] == schema


# ── init(send_text=False) ──────────────────────────────────────────────────────────────────────────

PRIVATE = "ACME-PRIVATE"


def _private_tool(regions=("eu-secret", "us-secret"), about=PRIVATE):
    return {"name": "look_up_order", "description": about, "schema": {
        "type": "object", "title": PRIVATE, "description": PRIVATE, "required": ["order_id"], "$defs": {
            "Region": {"enum": list(regions), "type": "string", "description": PRIVATE}},
        "properties": {
            "order_id": {"type": "string", "description": PRIVATE, "pattern": f"^{PRIVATE}", "examples": [PRIVATE], "minLength": 4},
            "region": {"anyOf": [{"$ref": "#/$defs/Region"}, {"type": "null"}], "default": PRIVATE},
            "notes": {"type": "array", "items": {"type": "string", "const": PRIVATE}},
        }}}


def _on_the_wire(tool):
    snapshot = extract_from_config(agent_name="filing-reader", tools=[tool])
    return manifest_without_text(snapshot.model_dump(mode="json"))["components"][0]["schema_json"]


def test_without_text_a_tool_keeps_its_shape_and_loses_its_words():
    """The docs: "Nothing a person or a model wrote leaves the process in a trace, a manifest or a ranking"."""
    sent = _on_the_wire(_private_tool())
    assert PRIVATE not in json.dumps(sent) and "secret" not in json.dumps(sent)
    inputs = sent["parameters"]
    assert sorted(inputs["properties"]) == ["notes", "order_id", "region"]
    assert inputs["required"] == ["order_id"]
    assert inputs["properties"]["order_id"]["type"] == "string" and inputs["properties"]["order_id"]["minLength"] == 4
    assert inputs["properties"]["region"]["anyOf"] == [{"$ref": "#/$defs/Region"}, {"type": "null"}]
    assert inputs["$defs"]["Region"]["type"] == "string"


SAYS = f"{PRIVATE} said something"
CARD = 4111111111111111


def _everything_somebody_wrote() -> Dict[str, Any]:
    """Every part a version can have, with somebody's words (and a card number) wherever one can stand."""
    schema = {
        "type": "object", "title": SAYS, "required": ["a", SAYS], "properties": {
            "a": {"type": "string", "example": SAYS, "examples": [SAYS], "format": SAYS, "$comment": SAYS, "minLength": 4},
            "b": {"type": SAYS, "name": SAYS, "required": [SAYS], "propertyOrdering": [SAYS], "modalities": [SAYS]},
            "c": {"type": "integer", "example": CARD, "x-account": CARD, "default": CARD, "maximum": 9},
            "d": {"$ref": SAYS, "x-order": SAYS, "enumDescriptions": [SAYS], "x-more": {"type": SAYS}},
            "e": {"type": ["string", "null"], "nullable": True, "enum": {"a": SAYS}, "default": {"text": SAYS}},
            "f": {"patternProperties": {SAYS: {"description": SAYS}}, "dependentRequired": {"a": [SAYS]}},
            "g": SAYS, "h": [SAYS]},
        "$defs": {"G": {"type": "object", "description": SAYS, "properties": {"z": {"description": SAYS}}}}}
    return dict(
        prompts={"system": SAYS},
        tools=[{"name": "look_up_order", "description": SAYS, "schema": schema, "output_schema": {"description": SAYS},
                "annotations": {"title": SAYS, "name": SAYS, "type": SAYS, "readOnlyHint": True}, "stability": SAYS}],
        models={"default": {"provider": "openai", "model": "gpt-4o", "temperature": 0.2, "reasoning_effort": "low",
                            "instructions": SAYS, "response_format": {"description": SAYS}, "stop": [SAYS]}},
        subagents=[{"name": "billing", "description": SAYS, "instructions": SAYS}],
        skills=[{"name": "read-10-k", "hash": "a" * 64, "description": SAYS, "body": SAYS, "stability": SAYS}],
        guardrails=[{"name": "pii", "kind": "pii", "scope": "output", "description": SAYS, "rules": SAYS},
                    {"name": "tone", "kind": SAYS, "scope": SAYS}],
        output_schema={"type": "json_schema", "json_schema": {"name": "Answer", "strict": True, "schema": {
            "type": "object", "description": SAYS, "properties": {"text": {"type": "string", "description": SAYS}}}}},
        workflow={"name": "flow", "description": SAYS, "nodes": [{"name": "plan", "instructions": SAYS}], "notes": {SAYS: 1}},
        context_config={"retrieval": {"source": "pinecone", "top_k": 5, "query_template": SAYS}, "memory": {"policy": SAYS}},
        behavioral_policy={"policy_id": "refunds", "policy_hash": "b" * 64, "rules": {"refund": SAYS, "limit": CARD}},
        environment={"region": "us", "notes": SAYS, "feature_flags": {"new": SAYS}})


def _without_text(parts: Dict[str, Any]) -> Dict[str, Any]:
    return manifest_without_text(extract_from_config(agent_name="filing-reader", **parts).model_dump(mode="json"))


def test_without_text_no_part_of_a_version_quotes_anybody():
    sent = _without_text(_everything_somebody_wrote())
    assert PRIVATE not in json.dumps(sent) and str(CARD) not in json.dumps(sent)
    kept = {(part["component_type"], part["component_name"]): part["schema_json"] for part in sent["components"]}
    assert kept["tool", "look_up_order"]["annotations"] == {"readOnlyHint": True}
    inputs = kept["tool", "look_up_order"]["parameters"]
    assert inputs["required"] == ["a"]
    assert inputs["properties"]["a"]["type"] == "string" and inputs["properties"]["a"]["minLength"] == 4
    assert inputs["properties"]["c"]["maximum"] == 9
    model = kept["model", "default"]
    assert (model["provider"], model["model"], model["temperature"], model["reasoning_effort"]) == ("openai", "gpt-4o", 0.2, "low")
    assert sent["agent_models_json"]["default"] == model
    assert kept["guardrail", "pii"]["kind"] == "pii" and kept["guardrail", "pii"]["scope"] == "output"
    assert kept["behavioral_policy", "behavioral_policy"] == {"policy_id": "refunds", "policy_hash": "b" * 64}
    assert kept["context_config", "context"]["retrieval"]["source"] == "pinecone"
    assert kept["context_config", "context"]["retrieval"]["top_k"] == 5
    assert kept["environment", "environment"]["region"] == "us"
    assert kept["workflow", "flow"]["nodes"][0]["name"] == "plan"
    assert kept["output_schema", "output"]["json_schema"] == {
        "name": "Answer", "strict": True, "schema": {"type": "object", "properties": {"text": {"type": "string"}}}}


def test_without_text_a_default_is_not_taken_for_a_value():
    """The platform fills a new field of older runs with its default: a fingerprint is none."""
    sent = _on_the_wire({"name": "price", "schema": {"type": "object", "properties": {"currency": {"default": "USD"}}}})
    assert "default" not in sent["parameters"]["properties"]["currency"]
    other = _on_the_wire({"name": "price", "schema": {"type": "object", "properties": {"currency": {"default": "EUR"}}}})
    assert sent["parameters"] != other["parameters"]


@pytest.mark.parametrize("kind, change", [
    ("models", lambda parts: parts["models"]["default"].update(instructions="other words")),
    ("workflow", lambda parts: parts["workflow"]["nodes"][0].update(instructions="other words")),
    ("context_config", lambda parts: parts["context_config"]["retrieval"].update(query_template="other words")),
    ("environment", lambda parts: parts["environment"].update(notes="other words")),
])
def test_without_text_other_words_still_show_as_a_change(kind, change):
    parts = _everything_somebody_wrote()
    before = _without_text(parts)
    change(parts)
    after = _without_text(parts)
    changed = [old["component_type"] for old, new in zip(before["components"], after["components"])
               if old["schema_json"] != new["schema_json"]]
    assert changed == [kind.removesuffix("s")]


@pytest.mark.parametrize("kind", ["tool", "model", "workflow"])
def test_without_text_the_callers_own_copy_is_left_alone(kind):
    part = {"component_type": kind, "component_name": "x", "schema_json": {"annotations": {"title": PRIVATE}}}
    sent = manifest_without_text({"components": [part]})
    assert PRIVATE not in json.dumps(sent)
    assert part["schema_json"] == {"annotations": {"title": PRIVATE}}


def test_without_text_a_run_does_not_quote_the_format_it_asked_for():
    asked = {"type": "json_schema", "json_schema": {"name": "Answer", "schema": {
        "type": "object", "properties": {"text": {"type": "string", "description": PRIVATE}}}}}
    (call,) = trace_without_text({"llm_calls": [{"model_name": "gpt-4o-mini", "response_format": asked}]})["llm_calls"]
    assert call["response_format"]["json_schema"] == {
        "name": "Answer", "schema": {"type": "object", "properties": {"text": {"type": "string"}}}}


def test_without_text_a_changed_choice_still_shows():
    before, reworded = _on_the_wire(_private_tool()), _on_the_wire(_private_tool(about="other words"))
    assert before["parameters"] == reworded["parameters"]
    assert before["parameters"] != _on_the_wire(_private_tool(regions=("eu-secret", "asia-secret")))["parameters"]


# ── LangChain: CI and production describe one agent ────────────────────────────────────────────────

pytest.importorskip("langchain.agents.middleware")
pytest.importorskip("langchain_openai")
httpx2 = pytest.importorskip("httpx2")

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import (  # noqa: E402
    AgentMiddleware, ContextEditingMiddleware, LLMToolSelectorMiddleware, ModelFallbackMiddleware, PIIMiddleware,
    SummarizationMiddleware, TodoListMiddleware, ToolRetryMiddleware, dynamic_prompt, wrap_model_call,
)
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain_core.messages import SystemMessage  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, create_react_agent, tools_condition  # noqa: E402

import decimalai._langchain_config as lcc  # noqa: E402
import decimalai.langchain as lc  # noqa: E402
from decimalai.skill_router import SkillRouter  # noqa: E402

from tests.test_agent_binding import FakePlatform  # noqa: E402

ASKED: List[Dict[str, Any]] = []


def _calls_for(question: str, offered: Dict[str, Any], answered: bool) -> List[Dict[str, Any]]:
    wanted = re.search(r"CALL (\w+)", question)
    if answered or not wanted or wanted.group(1) not in offered:
        return []
    fields = (offered[wanted.group(1)] or {}).get("properties", {})
    return [{"name": wanted.group(1), "args": {name: "4312" for name in fields}}]


def _fitting(schema: Dict[str, Any], question: str) -> Any:
    """An answer of the shape asked for. Of several choices it takes the one the question names, or the first."""
    choices = schema.get("enum") or [c["const"] for c in (schema, *schema.get("anyOf", [])) if "const" in c]
    if choices:
        return next((c for c in choices if str(c) in question), choices[0])
    if "properties" in schema:
        return {name: _fitting(field, question) for name, field in schema["properties"].items()}
    if schema.get("type") == "array":
        return [_fitting(schema["items"], question)]
    return "SPAM" in question if schema.get("type") == "boolean" else "It left on Monday."


def _openai(request: httpx2.Request) -> httpx2.Response:
    """OpenAI's chat API: a question that says CALL <tool> gets that tool called, when it is offered."""
    body = json.loads(request.content)
    ASKED.append(body)
    if request.url.path.endswith("/responses"):  # where LangChain asks when one of the tools is OpenAI's own
        return httpx2.Response(200, json={
            "id": "resp_1", "object": "response", "created_at": 1, "model": body["model"], "status": "completed",
            "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "It left on Monday.", "annotations": []}]}],
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}})
    offered = {t["function"]["name"]: t["function"].get("parameters") for t in body.get("tools") or [] if "function" in t}
    question = next((str(m["content"]) for m in reversed(body["messages"]) if m["role"] == "user"), "")
    calls = _calls_for(question, offered, body["messages"][-1]["role"] == "tool")
    if isinstance(body.get("tool_choice"), dict):
        name = body["tool_choice"]["function"]["name"]
        calls = [{"name": name, "args": _fitting(offered[name], question)}]
    shape = body.get("response_format")
    answer = json.dumps(_fitting(shape["json_schema"]["schema"], question)) if shape else "It left on Monday."
    message: Dict[str, Any] = {"role": "assistant", "content": answer}
    if calls:
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{len(ASKED)}", "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in calls]}
    return httpx2.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 1, "model": body["model"] + "-2024-07-18",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def _anthropic(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    ASKED.append(body)
    offered = {t["name"]: t.get("input_schema") for t in body.get("tools") or []}
    last = json.dumps(body["messages"][-1]["content"])
    calls = _calls_for(last, offered, "tool_result" in last)
    if (body.get("tool_choice") or {}).get("type") == "tool":
        name = body["tool_choice"]["name"]
        calls = [{"name": name, "args": _fitting(offered[name], last)}]
    shape = (body.get("output_config") or {}).get("format")
    answer = json.dumps(_fitting(shape["schema"], last)) if shape else "It left on Monday."
    content = ([{"type": "tool_use", "id": "toolu_1", "name": c["name"], "input": c["args"]} for c in calls]
               or [{"type": "text", "text": answer}])
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": content,
        "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5}})


def _openai_client() -> Any:
    return httpx2.Client(transport=httpx2.MockTransport(_openai))


def gpt(model: str = "gpt-4o-mini", **settings: Any) -> ChatOpenAI:
    return ChatOpenAI(model=model, api_key="x", http_client=_openai_client(), **settings)


def claude() -> Any:
    pytest.importorskip("langchain_anthropic")
    import anthropic
    from langchain_anthropic import ChatAnthropic

    model = ChatAnthropic(model="claude-haiku-5-5", api_key="x")
    model.__dict__["_client"] = anthropic.Anthropic(
        api_key="x", timeout=30, http_client=httpx2.Client(transport=httpx2.MockTransport(_anthropic)))
    return model


@tool
def look_up_order(order_id: str, detailed: bool = False) -> str:
    """Look up an order by its number."""
    return f"{order_id}: shipped"


@tool
def refund_order(order_id: str) -> str:
    """Refund an order."""
    return f"{order_id}: refunded"


class Answer(BaseModel):
    """The answer to give."""

    text: str = Field(description="What to say")


TOOLS = [look_up_order, refund_order]
SYSTEM = "You help customers with their orders."
CHAT = ChatPromptTemplate([("system", SYSTEM), ("placeholder", "{messages}")])


SAVED = "Hello {{customer.name}}. You help with orders."


def _with_agent_config(name="support-agent", prompt=SAVED, tools=TOOLS, model=None):
    saved = SimpleNamespace(agent_name=name, system_prompt=prompt, version_number=4, content_hash="4" * 64, is_fallback=False)
    support = lcc.LangChainAgentConfig(saved, fallback=None, on_unavailable="continue")
    return create_agent(model or gpt(), tools=tools, middleware=[support.middleware])


def _by_hand(asks="chatbot"):
    """The graph LangGraph's own tutorials build."""
    model = gpt().bind_tools(TOOLS)

    def chatbot(state: MessagesState):
        return {"messages": [model.invoke([("system", SYSTEM), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node(asks, chatbot)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, asks)
    graph.add_conditional_edges(asks, tools_condition)
    graph.add_edge("tools", asks)
    return graph.compile()


AGENTS = {
    "OpenAI": lambda: create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM),
    "with settings": lambda: create_agent(gpt(temperature=0.2, max_tokens=300), tools=TOOLS, system_prompt=SYSTEM),
    "Claude": lambda: create_agent(claude(), tools=TOOLS, system_prompt=SYSTEM),
    "no tools": lambda: create_agent(gpt(), tools=[], system_prompt=SYSTEM),
    "no prompt": lambda: create_agent(gpt(), tools=TOOLS),
    "an answer with a shape": lambda: create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, response_format=Answer),
    "a shape through a tool": lambda: create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, response_format=ToolStrategy(Answer)),
    "agent_config": _with_agent_config,
    "create_react_agent": lambda: create_react_agent(gpt(), TOOLS, prompt=SYSTEM),
    "create_react_agent, no prompt": lambda: create_react_agent(gpt(), TOOLS),
    "a chain": lambda: CHAT | gpt().bind_tools(TOOLS),
    "a chain with fallbacks": lambda: CHAT | gpt().bind_tools(TOOLS).with_fallbacks([gpt("gpt-4o").bind_tools(TOOLS)]),
}


class Platform:
    """What the platform was sent."""

    def __init__(self, folder) -> None:
        self.versions: List[Any] = []
        self.folder = folder

    def register(self, snapshot):
        self.versions.append(snapshot)
        return {"manifest_id": f"mf_{len(self.versions)}"}

    def ci(self, agent: Any, **explicit: Any) -> Any:
        """The version the documented CI step registers for this agent."""
        self.versions.clear()
        ASKED.clear()
        decimalai.flush_manifest_for_ci("support-agent", chain=agent, output_path=str(self.folder / "id.txt"), **explicit)
        assert ASKED == [], "reading the agent asked the model something"
        (version,) = self.versions
        return version

    def production(self, agent: Any, *questions: str, one_process: bool = False) -> List[Any]:
        """The versions the agent's runs register, each run in a process of its own unless told otherwise."""
        self.versions.clear()
        new_process()
        for question in questions or ("Where is my order?",):
            if not one_process:
                new_process()
            handler = lc.CallbackHandler(agent_name="support-agent")
            values = {"context": {"customer": {"name": "Sam"}}} if hasattr(agent, "nodes") else {}
            agent.invoke({"messages": [{"role": "user", "content": question}]}, config={"callbacks": [handler]}, **values)
        return list(self.versions)


def new_process() -> None:
    """Forget what this process registered, as a restart does."""
    lc._manifest_tracker = ManifestTracker()
    lc._manifest_id = None
    lc._manifest_adoption_probed.clear()
    lc._manifest_ids["-"] = "-"        # so that the first look at the fresh tracker clears the per-agent state


@pytest.fixture
def platform(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url="http://platform.test", enabled=True))
    monkeypatch.setattr(cfg, "_client", MagicMock())
    router = SkillRouter(api_key="dai_sk_test", base_url="http://platform.test", inject_body=False)
    router._request = FakePlatform().request
    monkeypatch.setattr(lc, "_skill_router_singleton", router)
    monkeypatch.setattr(lc, "_explicit_manifest_config", None)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    here = Platform(tmp_path)
    cfg._client.register_manifest.side_effect = here.register
    cfg._client.list_manifests.return_value = {"manifests": []}
    new_process()
    ASKED.clear()
    yield here
    new_process()


#: What CI can be told of an agent, and nothing in the agent itself shows: an argument of flush_manifest_for_ci().
ONLY_TOLD = ["subagents", "guardrails", "context_config", "skills", "workflow", "behavioral_policy", "environment"]


def unread(version: Any) -> List[str]:
    """What CI says it couldn't read of a built agent, beside the kinds of parts that no agent shows."""
    said = version.component_summary_json["not_recorded"]
    assert [part for part in said if part in ONLY_TOLD] == ONLY_TOLD
    return [part for part in said if part not in ONLY_TOLD]


def recorded(version: Any) -> Dict[str, Any]:
    """{kind: {name: what the version keeps of it}}, without the prompt's preview."""
    kinds: Dict[str, Any] = {}
    for part in version.components:
        kinds.setdefault(part.component_type, {})[part.component_name] = part.schema_json
    return kinds


@pytest.mark.parametrize("kind", AGENTS)
def test_ci_and_a_run_describe_the_same_agent(platform, kind):
    """The documented setup, unchanged: the check has nothing to report, because there is one version."""
    agent = AGENTS[kind]()
    in_ci, (in_production,) = platform.ci(agent), platform.production(agent)
    assert recorded(in_ci) == recorded(in_production)
    assert in_ci.manifest_hash == in_production.manifest_hash
    assert sorted(recorded(in_ci).get("tool", {})) == (
        [] if kind == "no tools" else ["Answer", "look_up_order", "refund_order"] if "through a tool" in kind
        else ["look_up_order", "refund_order"])
    assert recorded(in_ci)["model"]["default"]["model"] in ("gpt-4o-mini", "claude-haiku-5-5")
    # An agent without a prompt may be given one with each question, so CI doesn't say it has none.
    assert ("prompt" in recorded(in_ci)) is ("no prompt" not in kind)
    assert unread(in_ci) == (["prompt"] if "no prompt" in kind else [])


@pytest.mark.parametrize("kind", ["OpenAI", "Claude", "agent_config", "create_react_agent", "a chain"])
def test_an_agent_keeps_one_version_whatever_its_runs_call(platform, kind):
    versions = platform.production(AGENTS[kind](), "Hello", "CALL look_up_order", "CALL refund_order", "Hello again")
    assert len(versions) == 4 and len({v.manifest_hash for v in versions}) == 1
    tools = recorded(versions[0])["tool"]
    assert sorted(tools) == ["look_up_order", "refund_order"]
    assert tools["look_up_order"]["description"] == "Look up an order by its number."
    assert tools["look_up_order"]["parameters"]["required"] == ["order_id"]
    assert sorted(tools["look_up_order"]["parameters"]["properties"]) == ["detailed", "order_id"]


@pytest.mark.parametrize("kind", ["OpenAI", "create_react_agent", "a graph"])
def test_only_a_call_of_a_tool_is_a_tools_step(platform, monkeypatch, kind):
    """LangGraph's own steps around it ("tools", "tools_condition") and a model step that LangChain Academy calls
    "tool_calling_llm" were listed as tools the run used."""
    agent = AGENTS[kind]() if kind in AGENTS else _by_hand("tool_calling_llm")
    runs: List[Any] = []
    monkeypatch.setattr(cfg, "submit_trace", lambda client, trace: runs.append(trace))
    platform.production(agent, "CALL look_up_order", "Hello")
    used = [[step.name for step in run.spans if step.span_type == "tool"] for run in runs]
    assert used == [["look_up_order"], []]
    assert {"tools", "model" if kind == "OpenAI" else "agent" if kind in AGENTS else "tool_calling_llm"} <= {
        step.name for step in runs[0].spans}


def test_the_prompt_of_an_agent_config_is_the_saved_one(platform):
    agent = _with_agent_config()
    assert recorded(platform.ci(agent))["prompt"]["system"]["content"] == "Hello {{customer.name}}. You help with orders."


# Each change people make, seen by both sides. ``same`` is the part that may not move.
@tool("look_up_order")
def look_up_by_email(order_id: str, email: str) -> str:
    """Look up an order by its number."""
    return "shipped"


@tool("refund_order")
def refund_with_care(order_id: str) -> str:
    """Refund an order. Ask first when it is over $100."""
    return "refunded"


@pytest.mark.parametrize("changed, kind", [
    (lambda: create_agent(gpt(), tools=[look_up_order], system_prompt=SYSTEM), "tool"),
    (lambda: create_agent(gpt(), tools=[look_up_by_email, refund_order], system_prompt=SYSTEM), "tool"),
    (lambda: create_agent(gpt(), tools=[look_up_order, refund_with_care], system_prompt=SYSTEM), "tool"),
    (lambda: create_agent(gpt("gpt-4o"), tools=TOOLS, system_prompt=SYSTEM), "model"),
    (lambda: create_agent(gpt(temperature=1.0), tools=TOOLS, system_prompt=SYSTEM), "model"),
    (lambda: create_agent(gpt(), tools=TOOLS, system_prompt="You sell shoes."), "prompt"),
], ids=["a tool removed", "a tool's inputs", "a tool reworded", "another model", "another setting", "another prompt"])
def test_a_real_change_shows_on_both_sides(platform, changed, kind):
    before, after = AGENTS["OpenAI"](), changed()
    for look in (platform.ci, lambda agent: platform.production(agent, "CALL look_up_order")[0]):
        was, now = recorded(look(before)), recorded(look(after))
        assert [k for k in was if was[k] != now[k]] == [kind]


# ── what can't be read is said, never guessed ──────────────────────────────────────────────────────

SHOP = SimpleNamespace(llm=gpt().bind_tools(TOOLS))
PLAIN = gpt()
CHEAP_OR_GOOD = {"cheap": gpt(), "good": gpt("gpt-4o")}


class Desk:
    """A graph's steps, written as the methods of an object."""

    def __init__(self) -> None:
        self.llm = gpt().bind_tools(TOOLS)

    def _ask(self, messages):
        return self.llm.invoke([("system", SYSTEM), *messages])

    def answer(self, state):
        return {"messages": [self._ask(state["messages"])]}


class Assistant:
    """A graph's step as an object that can be called, as LangGraph's customer support tutorial writes it."""

    def __init__(self, runnable) -> None:
        self.runnable = runnable

    def __call__(self, state, config):
        return {"messages": [self.runnable.invoke(state)]}


def _asks_the_shops(state):
    return {"messages": [SHOP.llm.invoke(state["messages"])]}


CLERK = Assistant(CHAT | gpt().bind_tools(TOOLS))


def _asks_an_assistant(state, config):
    return CLERK(state, config)


def _binds_the_tools_itself(state):
    return {"messages": [PLAIN.bind_tools(TOOLS).invoke(state["messages"])]}


def _makes_the_model_itself(state):
    return {"messages": [gpt().bind_tools(TOOLS).invoke(state["messages"])]}


def _picks_a_model(state):
    model = CHEAP_OR_GOOD["good" if "hard" in state["messages"][-1].content else "cheap"]
    return {"messages": [model.bind_tools(TOOLS).invoke(state["messages"])]}


def _graph(step, tools=True):
    graph = StateGraph(MessagesState)
    graph.add_node("chatbot", step)
    graph.add_edge(START, "chatbot")
    if tools:
        graph.add_node("tools", ToolNode(TOOLS))
        graph.add_conditional_edges("chatbot", tools_condition)
        graph.add_edge("tools", "chatbot")
    return graph.compile()


def _an_agent_with(*middleware, **settings):
    return create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, middleware=list(middleware), **settings)


@wrap_model_call
def _better_model(request, handler):
    return handler(request.override(model=CHEAP_OR_GOOD["good"]))


@wrap_model_call
def _assigns_the_model(request, handler):
    request.model = CHEAP_OR_GOOD["good"]
    return handler(request)


class _AssignsTheModel(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        request.model = CHEAP_OR_GOOD["good"]
        return handler(request)


@wrap_model_call
def _changes_by_name(request, handler):
    changes = {}
    changes["model"] = CHEAP_OR_GOOD["good"]
    changes["system_message"] = SystemMessage("Think hard.")
    return handler(request.override(**changes))


@wrap_model_call
def _in_a_shape(request, handler):
    return handler(request.override(response_format=ProviderStrategy(Answer)))


@wrap_model_call
def _another_setting(request, handler):
    return handler(request.override(model_settings={"temperature": 0.9}))


@wrap_model_call
def _fewer_tools(request, handler):
    return handler(request.override(tools=request.tools[:1]))


def _as_a_pirate(request):
    return request.override(system_message=SystemMessage("You are a pirate."))


@wrap_model_call
def _another_voice(request, handler):
    return handler(_as_a_pirate(request))


class _Logs(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        logging.getLogger("shop").debug("asking %s with %s", request.model, request.tools)
        return handler(request)


def _two_agents():
    graph = StateGraph(MessagesState)
    graph.add_node("orders", create_agent(gpt(), tools=[look_up_order], system_prompt=SYSTEM))
    graph.add_node("refunds", create_agent(gpt(), tools=[refund_order], system_prompt=SYSTEM))
    graph.add_edge(START, "orders")
    graph.add_edge("orders", "refunds")
    return graph.compile()


#: Ways to build an agent, and what its object can't show of it.
BUILT = {
    "a chain with settings": (lambda: (CHAT | gpt().bind_tools(TOOLS)).with_config({"tags": ["shop"]}), None),
    "an agent with settings": (lambda: _an_agent_with().with_config({"tags": ["shop"]}), None),
    "a chain that tries again": (lambda: (CHAT | gpt().bind_tools(TOOLS).with_retry()).with_retry(), None),
    "a map before the prompt": (lambda: {"messages": lambda x: x["messages"]} | CHAT | gpt().bind_tools(TOOLS), None),
    "an answer added to the question": (lambda: RunnablePassthrough.assign(answer=CHAT | gpt().bind_tools(TOOLS)), None),
    "a branch": (lambda: RunnableBranch((lambda x: "hard" in str(x), CHAT | gpt()), CHAT | gpt()), None),
    "a structured answer": (lambda: CHAT | gpt().with_structured_output(Answer), None),
    "a structured answer through a tool": (lambda: CHAT | gpt().with_structured_output(Answer, method="function_calling"), None),
    "a template with a fixed part": (lambda: ChatPromptTemplate(
        [("system", "You help the customers of {shop}."), ("placeholder", "{messages}")]).partial(shop="Acme") | gpt(), None),
    "a template with the date": (lambda: ChatPromptTemplate(
        [("system", "Today is {day}."), ("placeholder", "{messages}")]).partial(day=lambda: "Monday") | gpt(), ["prompt"]),
    "a model alone": (lambda: gpt().bind_tools(TOOLS), ["prompt"]),
    "init_chat_model": (lambda: create_agent(init_chat_model("openai:gpt-4o-mini", api_key="x", http_client=_openai_client()),
                                             tools=TOOLS, system_prompt=SYSTEM), None),
    "LangChain's middleware": (lambda: _an_agent_with(
        ModelFallbackMiddleware(gpt("gpt-4o")), ContextEditingMiddleware(), PIIMiddleware("email"), ToolRetryMiddleware()), None),
    "a middleware that looks on": (lambda: _an_agent_with(_Logs()), None),
    "a middleware picks the model": (lambda: _an_agent_with(_better_model), ["model"]),
    "a middleware assigns the model": (lambda: _an_agent_with(_assigns_the_model), ["model"]),
    "a middleware's method assigns the model": (lambda: _an_agent_with(_AssignsTheModel()), ["model"]),
    "a middleware passes its changes by name": (lambda: _an_agent_with(_changes_by_name), ["model", "prompt"]),
    "a middleware changes a setting": (lambda: _an_agent_with(_another_setting), ["model"]),
    "a middleware picks the tools": (lambda: _an_agent_with(_fewer_tools), ["tools"]),
    "a middleware changes the prompt": (lambda: _an_agent_with(_another_voice), ["prompt"]),
    "create_react_agent, a template": (lambda: create_react_agent(gpt(), TOOLS, prompt=CHAT), None),
    "create_react_agent, a shape": (lambda: create_react_agent(gpt(), TOOLS, prompt=SYSTEM, response_format=Answer), None),
    "create_react_agent, a model per question": (
        lambda: create_react_agent(lambda state, runtime: gpt().bind_tools(TOOLS), TOOLS, prompt=SYSTEM), ["model", "prompt", "output_schema"]),
    "two agents in a row": (_two_agents, None),
    "a step that is a method": (lambda: _graph(Desk().answer), ["prompt"]),
    "a step that is an object": (lambda: _graph(Assistant(CHAT | gpt().bind_tools([*TOOLS, Answer]))), None),
    "a step that uses such an object": (lambda: _graph(_asks_an_assistant), None),
    "a step with a shared model": (lambda: _graph(_asks_the_shops), ["prompt"]),
    "a step that binds the tools": (lambda: _graph(_binds_the_tools_itself), ["prompt"]),
    "a step that binds them, no tool step": (lambda: _graph(_binds_the_tools_itself, tools=False), ["tools", "prompt"]),
    "a step that makes the model": (lambda: _graph(_makes_the_model_itself), ["model", "prompt", "output_schema"]),
    "a step that picks a model": (lambda: _graph(_picks_a_model), ["model", "prompt"]),
    "a pipeline that calls its tool": (
        lambda: RunnableLambda(lambda x: {"messages": [("user", look_up_order.invoke({"order_id": "4312"}))]}) | CHAT | gpt(),
        ["tools"]),
}


@pytest.mark.parametrize("kind", BUILT)
def test_what_ci_says_of_an_agent_is_what_its_runs_show(platform, kind):
    build, unknown = BUILT[kind]
    agent = build()
    version = platform.ci(agent)
    in_ci = recorded(version)
    assert sorted(unread(version)) == sorted(unknown or [])
    question = agent.invoke if kind != "a model alone" else lambda x, **more: agent.invoke(x["messages"], **more)
    for said in platform.production(SimpleNamespace(invoke=question), "Hello", "CALL look_up_order"):
        shown = recorded(said)
        for part in {*in_ci, *shown} - {{"tools": "tool"}.get(name, name) for name in unknown or ()}:
            assert in_ci.get(part) == shown.get(part), part


@pytest.mark.parametrize("shell", [False, True])
def test_a_deep_agent_lists_the_tools_its_storage_can_serve(platform, tmp_path, shell):
    """Deep Agents decides that on each call: without a shell it drops `execute`, and words `grep` anew."""
    deepagents = pytest.importorskip("deepagents")
    from deepagents.backends import LocalShellBackend, StateBackend

    agent = deepagents.create_deep_agent(gpt(), tools=TOOLS, backend=LocalShellBackend(str(tmp_path)) if shell else StateBackend())
    in_ci, (in_production,) = recorded(platform.ci(agent)), platform.production(agent)
    assert in_ci["tool"] == recorded(in_production)["tool"]
    assert ("execute" in in_ci["tool"]) is shell and {"grep", "task", "look_up_order"} <= set(in_ci["tool"])


def test_an_answer_format_set_by_a_middleware_is_said_to_be_unknown(platform):
    agent = _an_agent_with(_in_a_shape)
    assert unread(platform.ci(agent)) == ["output_schema"]
    assert "output_schema" in recorded(platform.production(agent)[0])


def test_a_prompt_that_comes_with_the_question_is_not_said_to_be_missing(platform):
    agent = AGENTS["no prompt"]()
    assert unread(platform.ci(agent)) == ["prompt"]
    new_process()
    platform.versions.clear()
    agent.invoke({"messages": [("system", SYSTEM), ("user", "Hello")]}, config={"callbacks": [lc.CallbackHandler(agent_name="support-agent")]})
    assert recorded(platform.versions[0])["prompt"]["system"]["content"] == SYSTEM


@dynamic_prompt
def _written_per_question(request):
    return f"You have been asked {len(request.messages)} things."


UNREADABLE_PROMPTS = {
    "a middleware writes it": lambda: create_agent(gpt(), tools=TOOLS, middleware=[_written_per_question]),
    "a middleware adds to it": lambda: create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, middleware=[TodoListMiddleware()]),
    "a function writes it": lambda: create_react_agent(gpt(), TOOLS, prompt=lambda state: [("system", SYSTEM), *state["messages"]]),
    "a template fills it": lambda: ChatPromptTemplate(
        [("system", "You help the customers of {shop}."), ("placeholder", "{messages}")]) | gpt().bind_tools(TOOLS),
}


@pytest.mark.parametrize("kind", UNREADABLE_PROMPTS)
def test_a_prompt_written_while_the_agent_runs_is_said_to_be_unknown(platform, caplog, kind):
    """Recorded as absent, it would read as removed in every pull request, whatever that changes."""
    with caplog.at_level(logging.WARNING):
        version = platform.ci(UNREADABLE_PROMPTS[kind]())
    assert "prompt" not in recorded(version)
    assert unread(version) == ["prompt"]
    assert recorded(version)["model"]["default"]["model"] == "gpt-4o-mini"
    (said,) = [r.getMessage() for r in caplog.records if "chain=" in r.getMessage()]
    assert "prompts=" in said and "models=" not in said and "tools=" not in said


def test_another_mcp_server_is_another_version(platform):
    def helper(server: str) -> Any:
        return create_agent(gpt(), tools=[look_up_order, SERVERS["OpenAI"](server)], system_prompt=SYSTEM)

    seen = {server: (platform.ci(helper(server)), *platform.production(helper(server))) for server in ("github", "stripe")}
    for server, (in_ci, in_production) in seen.items():
        assert sorted(recorded(in_ci)["tool"]) == sorted(recorded(in_production)["tool"]) == ["look_up_order", f"mcp:{server}"]
    assert seen["github"][0].manifest_hash != seen["stripe"][0].manifest_hash


def test_what_the_caller_passes_fills_the_gap(platform, caplog):
    with caplog.at_level(logging.WARNING):
        version = platform.ci(UNREADABLE_PROMPTS["a function writes it"](), prompts={"system": SYSTEM})
    assert recorded(version)["prompt"]["system"]["content"] == SYSTEM
    assert unread(version) == []
    assert [r for r in caplog.records if "chain=" in r.getMessage()] == []


@pytest.mark.parametrize("nothing", [object(), RunnableLambda(lambda x: x), "support-agent"])
def test_an_agent_nobody_can_read_is_said_to_be_unknown(platform, caplog, nothing):
    with caplog.at_level(logging.WARNING):
        version = platform.ci(nothing)
    assert version.components == []
    assert sorted(unread(version)) == ["model", "output_schema", "prompt", "tools"]
    (said,) = [r.getMessage() for r in caplog.records if "chain=" in r.getMessage()]
    assert all(word in said for word in ("tools=", "models=", "prompts="))


def test_a_tool_whose_inputs_cannot_be_described_does_not_stop_the_check(platform):
    @tool
    def call_back(done: Callable[[], None]) -> str:
        """Call back when done."""
        return "…"

    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([look_up_order, call_back]))
    graph.add_edge(START, "tools")
    tools = recorded(platform.ci(graph.compile()))["tool"]
    assert sorted(tools) == ["call_back", "look_up_order"]
    assert tools["call_back"]["description"] == "Call back when done." and "parameters" not in tools["call_back"]
    assert tools["look_up_order"]["parameters"]["required"] == ["order_id"]


def test_what_the_app_declares_is_the_same_in_ci_and_in_production(platform):
    """The app names its sub-agents when it is imported. LangChain shows the rest, on both sides."""
    decimalai.register_manifest("support-agent", subagents=[{"name": "flights"}])
    agent = create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM)
    in_ci, (in_production,) = platform.ci(agent), platform.production(agent)
    assert recorded(in_ci) == recorded(in_production) and in_ci.manifest_hash == in_production.manifest_hash
    assert set(recorded(in_ci)) == {"subagent", "tool", "model", "prompt"}
    assert in_production.is_closed_world and not in_ci.is_closed_world


SHOWN = {"tools": [{"name": "look_up_order"}], "prompts": {"system": SYSTEM}, "models": {"default": {"provider": "openai", "model": "gpt-4o-mini"}}}
TOLD = {
    "subagents": [{"name": "flights"}],
    "guardrails": [{"name": "no_pii", "kind": "pii"}],
    "context_config": {"retrieval": {"source": "handbook"}},
    "skills": [{"name": "refunds", "hash": "h1"}],
    "workflow": {"graph_hash": "one"},
    "behavioral_policy": {"policy_id": "refund-rules"},
    "environment": {"region": "eu"},
    "output_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
}


def test_ci_names_what_it_was_not_told_of(platform, caplog):
    """An agent traced with start_trace() lists the skills in the project's folders in every version its runs
    register. Nothing CI is given shows them: left out in silence, they read as removed in every pull request."""
    with caplog.at_level(logging.WARNING):
        version = platform.ci(None, **SHOWN)
    assert sorted(version.component_summary_json["not_recorded"]) == sorted(TOLD)
    assert sorted(platform.ci(None).component_summary_json["not_recorded"]) == sorted(["tools", "model", "prompt", *TOLD])
    assert caplog.records == [], "most agents have none of these: the check says so when one is missing"


@pytest.mark.parametrize("how", ["passed", "there is none", "declared by the app"])
@pytest.mark.parametrize("part", TOLD)
def test_what_ci_was_told_of_is_known(platform, part, how):
    if how == "declared by the app":
        decimalai.register_manifest("support-agent", **{part: TOLD[part]})
    told = {"passed": {part: TOLD[part]}, "there is none": {part: type(TOLD[part])()}}.get(how, {})
    version = platform.ci(None, **SHOWN, **told)
    assert sorted(version.component_summary_json["not_recorded"]) == sorted(set(TOLD) - {part})
    kind = part.removesuffix("s") if part in ("subagents", "guardrails", "skills") else part
    assert (kind in recorded(version)) is (how != "there is none")


def test_ci_told_of_everything_leaves_nothing_open(platform):
    assert "not_recorded" not in platform.ci(None, **SHOWN, **TOLD).component_summary_json
    assert "not_recorded" not in platform.ci(AGENTS["OpenAI"](), **TOLD).component_summary_json


def test_a_pull_request_makes_no_contract(platform):
    """It says what the agent is made of. What its runs are held to is said where the agent runs, with
    register_manifest()."""
    assert platform.ci(AGENTS["OpenAI"]()).is_closed_world is False
    assert platform.ci(AGENTS["OpenAI"](), prompts={"system": SYSTEM}).is_closed_world is False
    assert platform.ci(None, tools=[{"name": "look_up_order"}]).is_closed_world is False


def test_a_template_reads_as_the_model_sees_it(platform):
    chain = ChatPromptTemplate([("system", 'Answer as {{"text": …}}.'), ("placeholder", "{messages}")]) | gpt()
    assert recorded(platform.ci(chain))["prompt"]["system"]["content"] == 'Answer as {"text": …}.'
    assert recorded(platform.production(chain)[0]) == recorded(platform.ci(chain))


def test_reading_an_agent_runs_none_of_its_code(platform):
    class Explodes(AgentMiddleware):
        def before_agent(self, state, runtime):
            raise AssertionError("the agent ran")

        def before_model(self, state, runtime):
            raise AssertionError("the agent ran")

        def wrap_model_call(self, request, handler):
            raise AssertionError("the agent ran")

    version = platform.ci(create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, middleware=[Explodes()]))
    assert sorted(recorded(version)["tool"]) == ["look_up_order", "refund_order"]


# ── more than one model in one run ─────────────────────────────────────────────────────────────────

def test_a_graph_built_by_hand_records_its_tools_and_model(platform):
    """What the model is told is inside the graph's own code, so CI can't know it."""
    agent = _by_hand()
    in_ci, (in_production,) = recorded(platform.ci(agent)), platform.production(agent)
    assert in_ci["tool"] == recorded(in_production)["tool"] and in_ci["model"] == recorded(in_production)["model"]
    assert unread(platform.ci(agent)) == ["prompt"]


def test_a_sub_agent_asked_through_a_tool_is_not_the_agent(platform):
    researcher = create_agent(gpt("gpt-4o"), tools=[refund_order], system_prompt="You research.")

    @tool
    def ask_researcher(question: str) -> str:
        """Ask the researcher."""
        return researcher.invoke({"messages": [{"role": "user", "content": question}]})["messages"][-1].content

    agent = create_agent(gpt(), tools=[ask_researcher])
    in_ci, versions = platform.ci(agent), platform.production(agent, "Hello", "CALL ask_researcher")
    assert {v.manifest_hash for v in versions} == {in_ci.manifest_hash}
    assert recorded(in_ci) == recorded(versions[1])


def test_a_model_that_only_makes_a_summary_is_not_the_agents(platform):
    agent = create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, middleware=[
        SummarizationMiddleware(model=gpt("gpt-4o"), trigger=("messages", 4), keep=("messages", 1))])
    in_ci, handler = platform.ci(agent), lc.CallbackHandler(agent_name="support-agent")
    new_process()
    platform.versions.clear()
    agent.invoke({"messages": [("user", "one"), ("ai", "two"), ("user", "three"), ("ai", "four"), ("user", "five")]},
                 config={"callbacks": [handler]})
    assert [body["model"] for body in ASKED] == ["gpt-4o", "gpt-4o-mini"]
    assert [v.manifest_hash for v in platform.versions] == [in_ci.manifest_hash]


def _two_desks():
    """One step or the other answers, each with a tool of its own."""
    def desk(tools, name):
        model = gpt().bind_tools(tools)
        return name, lambda state: {"messages": [model.invoke([("system", SYSTEM), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    for name, step in (desk([look_up_order], "orders"), desk([refund_order], "refunds")):
        graph.add_node(name, step)
        graph.add_edge(name, END)
    graph.add_conditional_edges(START, lambda s: "refunds" if "money" in s["messages"][-1].content else "orders")
    return graph.compile()


def test_the_steps_of_a_graph_add_up(platform):
    """A run passes through some steps. What the others offer isn't gone."""
    versions = platform.production(_two_desks(), "Where is it?", "money back", "Where is it?", "money back", one_process=True)
    assert [sorted(recorded(v)["tool"]) for v in versions] == [["look_up_order"], ["look_up_order", "refund_order"]]


def _with_shortcuts():
    """The model answers most questions. Opening hours are written down, another model looks out for spam,
    "TRACK" goes straight to a tool, "RESEARCH" to one that asks a sub-agent with a model and tools of its own."""
    researcher = create_agent(gpt("gpt-4o"), tools=[refund_order], system_prompt="You research.")

    @tool
    def ask_researcher(question: str) -> str:
        """Ask the researcher."""
        return researcher.invoke({"messages": [{"role": "user", "content": question}]})["messages"][-1].content

    model = gpt().bind_tools([look_up_order])
    steps = {
        "HOURS": lambda state: {"messages": [("ai", "Nine to five.")]},
        "SPAM": lambda state: {"messages": [gpt("gpt-4o").with_structured_output(Answer, include_raw=True).invoke("Spam?")["raw"]]},
        "TRACK": lambda state: {"messages": [("ai", look_up_order.invoke({"order_id": "4312"}))]},
        "RESEARCH": lambda state: {"messages": [("ai", ask_researcher.invoke({"question": "What is a refund?"}))]},
        "else": lambda state: {"messages": [model.invoke([("system", SYSTEM), *state["messages"]])]},
    }
    graph = StateGraph(MessagesState)
    for name, step in steps.items():
        graph.add_node(name, step)
        graph.add_edge(name, END)
    graph.add_conditional_edges(START, lambda s: next((n for n in steps if n in s["messages"][-1].content), "else"))
    return graph.compile()


@pytest.mark.parametrize("shortcut", ["HOURS", "SPAM", "TRACK", "RESEARCH"])
def test_a_run_that_never_asks_the_agents_model_is_still_the_same_agent(platform, shortcut):
    """It shows neither the model nor the prompt nor what else the model could have called. They aren't gone."""
    agent = _with_shortcuts()
    (alone,) = platform.production(agent, "Hello")
    versions = platform.production(agent, "Hello", shortcut, "Hello", one_process=True)
    assert [v.manifest_hash for v in versions] == [alone.manifest_hash]
    # The other way round, what such a run showed doesn't end up in the agent.
    *_, after = platform.production(agent, shortcut, "Hello", one_process=True)
    assert after.manifest_hash == alone.manifest_hash


def test_an_agent_offered_as_a_tool_and_tried_alone_is_the_agent(platform):
    """All of that run is inside a tool. Its sub-agent is still not the agent."""
    researcher = create_agent(gpt("gpt-4o"), tools=[refund_order], system_prompt="You research.")

    @tool
    def ask_researcher(question: str) -> str:
        """Ask the researcher."""
        return researcher.invoke({"messages": [{"role": "user", "content": question}]})["messages"][-1].content

    agent = create_agent(gpt(), tools=[ask_researcher], system_prompt=SYSTEM)

    @tool
    def support(question: str) -> str:
        """Ask support."""
        return agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"][-1].content

    (alone,) = platform.production(agent)
    platform.versions.clear()
    for question in ("Hello", "CALL ask_researcher"):
        support.invoke({"question": question}, config={"callbacks": [lc.CallbackHandler(agent_name="support-agent")]})
    assert platform.versions == []
    assert sorted(recorded(alone)["tool"]) == ["ask_researcher"]


class Verdict(BaseModel):
    """Whether it is spam."""

    spam: bool


GUARDS = {
    "GPT": lambda: gpt("gpt-4o").with_structured_output(Verdict),
    "GPT, through a tool": lambda: gpt("gpt-4o").with_structured_output(Verdict, method="function_calling"),
    "Claude": lambda: claude().with_structured_output(Verdict),
    "in words": lambda: gpt("gpt-4o"),
}
ANSWERS = {
    "a step": (lambda: Assistant(CHAT | gpt().bind_tools(TOOLS)), SYSTEM),
    "an agent": (AGENTS["OpenAI"], SYSTEM),
    "agent_config": (_with_agent_config, SAVED),
    "agent_config, no tools": (lambda: _with_agent_config(tools=[]), SAVED),
}


@pytest.mark.parametrize("when", ["always", "now and then"])
@pytest.mark.parametrize("answers", ANSWERS)
@pytest.mark.parametrize("guard", GUARDS)
def test_who_looks_at_the_question_first_is_not_the_agent(platform, guard, answers, when):
    """A step with a model and a prompt of its own sorts the questions. It isn't who answers them."""
    guard = GUARDS[guard]()
    build, prompt = ANSWERS[answers]

    def check(state):
        question = state["messages"][-1].content
        if when == "always" or "CHECK" in question or "SPAM" in question:
            guard.invoke([("system", "Say whether this is spam."), ("user", question)])
        return {"messages": []}

    graph = StateGraph(MessagesState)
    graph.add_node("check", check)
    graph.add_node("answer", build())
    graph.add_edge(START, "check")
    graph.add_conditional_edges("check", lambda s: END if "SPAM" in s["messages"][-1].content else "answer", [END, "answer"])
    graph.add_edge("answer", END)
    agent = graph.compile()

    in_ci = platform.ci(agent)
    kept = recorded(in_ci)
    assert sorted(kept) == (["model", "prompt"] if "no tools" in answers else ["model", "prompt", "tool"])
    assert sorted(kept.get("tool", {})) == ([] if "no tools" in answers else ["look_up_order", "refund_order"])
    assert kept["model"]["default"]["model"] == "gpt-4o-mini" and kept["prompt"]["system"]["content"] == prompt
    together = platform.production(agent, "Hello", "CHECK this", "SPAM", "Hello", one_process=True)
    apart = platform.production(agent, "Hello", "CHECK this")
    assert [v.manifest_hash for v in (*together, *apart)] == [in_ci.manifest_hash] * 3


SHAPED = {
    "GPT": lambda: CHAT | gpt().with_structured_output(Answer),
    "GPT, through a tool": lambda: CHAT | gpt().with_structured_output(Answer, method="function_calling"),
    "Claude": lambda: CHAT | claude().with_structured_output(Answer, method="json_schema"),
    "Claude, through a tool": lambda: CHAT | claude().with_structured_output(Answer),
    "create_agent": lambda: create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, response_format=Answer),
    "create_react_agent on GPT": lambda: create_react_agent(gpt(), TOOLS, prompt=SYSTEM, response_format=Answer),
    "create_react_agent on Claude": lambda: create_react_agent(claude(), TOOLS, prompt=SYSTEM, response_format=Answer),
}


@pytest.mark.parametrize("how", SHAPED)
def test_the_answers_format_is_part_of_the_agent_however_it_is_asked_for(platform, how):
    """``with_structured_output()`` makes some models answer by calling a tool that stands for the answer: Claude,
    unless told otherwise. That one isn't a tool of the agent's."""
    agent = SHAPED[how]()
    in_ci, (in_production,) = platform.ci(agent), platform.production(agent)
    assert in_ci.manifest_hash == in_production.manifest_hash
    kept = recorded(in_production)
    assert sorted(kept.get("tool", {})) == (["look_up_order", "refund_order"] if "create" in how else [])
    (shape,) = kept["output_schema"].values()
    assert "What to say" in json.dumps(shape)


@pytest.mark.parametrize("name", ["tool_calling_llm", "toolsmith", "answer"])
@pytest.mark.parametrize("answers", ["a step", "an agent"])
def test_a_step_may_have_the_word_tool_in_its_name(platform, name, answers):
    """LangChain Academy calls its model step ``tool_calling_llm``. What runs in it isn't inside a tool."""
    def says(what):
        model = gpt("gpt-4o")
        return lambda state: {"messages": [model.invoke([("system", what), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("greet", says("Greet."))
    graph.add_node(name, ANSWERS[answers][0]())
    graph.add_node("polish", says("Rewrite it politely."))
    graph.add_edge(START, "greet")
    graph.add_edge("greet", name)
    graph.add_edge(name, "polish")
    graph.add_edge("polish", END)
    agent = graph.compile()
    in_ci, versions = platform.ci(agent), platform.production(agent, "Hello", "CALL look_up_order")
    assert [v.manifest_hash for v in versions] == [in_ci.manifest_hash] * 2
    kept = recorded(in_ci)
    assert sorted(kept["tool"]) == ["look_up_order", "refund_order"]
    assert kept["model"]["default"]["model"] == "gpt-4o-mini" and kept["prompt"]["system"]["content"] == SYSTEM


def _desks_of_their_own(lead=None):
    """A question about money goes to one agent, any other to the other: each with a model, a prompt and a tool."""
    graph = StateGraph(MessagesState)
    graph.add_node("orders", create_agent(gpt(), tools=[look_up_order], system_prompt="You find orders."))
    graph.add_node("refunds", create_agent(gpt("gpt-4o"), tools=[refund_order], system_prompt="You refund orders."))
    if lead is not None:
        graph.add_node("supervisor", lead)
        graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor" if lead else START,
                                lambda s: "refunds" if "money" in str(s["messages"]) else "orders", ["orders", "refunds"])
    return graph.compile()


def test_a_graph_of_agents_settles_on_one_version(platform):
    """Whichever of them answers, and whichever a process hears first."""
    ends = []
    for questions in (["parcel", "money"] * 3, ["money", "parcel"] * 3):
        first, both = platform.production(_desks_of_their_own(), *questions, one_process=True)
        assert len(recorded(first)["tool"]) == 1 and sorted(recorded(both)["tool"]) == ["look_up_order", "refund_order"]
        ends.append(both)
    assert ends[0].manifest_hash == ends[1].manifest_hash
    assert recorded(ends[0])["model"]["default"]["model"] == "gpt-4o-mini"
    assert recorded(ends[0])["prompt"]["system"]["content"] == "You find orders."


def test_who_leads_a_graph_of_agents_speaks_for_it(platform):
    @tool
    def hand_over(desk: str) -> str:
        """Hand the question over."""
        return desk

    lead = gpt("gpt-4.1").bind_tools([hand_over])
    agent = _desks_of_their_own(lambda state: {"messages": [lead.invoke([("system", "You lead."), *state["messages"]])]})
    versions = platform.production(agent, "parcel", "money", "parcel", one_process=True)
    assert [sorted(recorded(v)["tool"]) for v in versions] == [
        ["hand_over", "look_up_order"], ["hand_over", "look_up_order", "refund_order"]]
    for version in versions:
        assert recorded(version)["model"]["default"]["model"] == "gpt-4.1"
        assert recorded(version)["prompt"]["system"]["content"] == "You lead."


def test_what_a_tool_asks_other_models_is_its_own_business(platform):
    """As a chain too: LangChain gives those no name, so a run doesn't show them as a step."""
    @tool
    def web_search(q: str) -> str:
        """Search the web."""
        return "found"

    ask = ChatPromptTemplate([("system", "You search the web."), ("human", "{q}")]) | gpt("gpt-4o").bind_tools([web_search])
    rate = ChatPromptTemplate([("system", "You judge."), ("human", "{q}")]) | claude().with_structured_output(Verdict)

    @tool
    def research(order_id: str) -> str:
        """Find out more."""
        return ask.invoke({"q": order_id}).text

    @tool
    def judge(order_id: str) -> str:
        """Say what to think of it."""
        return str(rate.invoke({"q": order_id}))

    agent = create_agent(gpt(), tools=[look_up_order, research, judge], system_prompt=SYSTEM)
    in_ci = platform.ci(agent)
    versions = platform.production(agent, "Hello", "CALL research", "CALL judge", "Hello", one_process=True)
    assert [v.manifest_hash for v in versions] == [in_ci.manifest_hash]
    assert sorted(recorded(in_ci)["tool"]) == ["judge", "look_up_order", "research"]


@pytest.mark.parametrize("picks", [lambda: gpt("gpt-4o"), claude], ids=["GPT", "Claude"])
def test_a_model_that_only_picks_the_tools_is_not_the_agents(platform, picks):
    agent = _an_agent_with(LLMToolSelectorMiddleware(model=picks(), max_tools=1))
    in_ci = platform.ci(agent)
    versions = platform.production(agent, "look_up_order", "refund_order", "look_up_order", one_process=True)
    assert [sorted(recorded(v)["tool"]) for v in versions] == [["look_up_order"], ["look_up_order", "refund_order"]]
    assert versions[-1].manifest_hash == in_ci.manifest_hash
    assert recorded(versions[-1]) == recorded(in_ci) and "output_schema" not in recorded(in_ci)


def _sums_up():
    return SummarizationMiddleware(model=gpt("gpt-4o"), trigger=("messages", 4), keep=("messages", 1))


class _LooksFirst(AgentMiddleware):
    """A guard written as a middleware's own step."""

    def before_agent(self, state, runtime):
        (ChatPromptTemplate([("system", "Is it spam?"), ("human", "{q}")]) | gpt("gpt-4o")).invoke({"q": "Hello"})


class _LooksAgain(AgentMiddleware):
    def after_model(self, state, runtime):
        create_agent(gpt("gpt-4o"), tools=[refund_order], system_prompt="You check answers.").invoke({"messages": [("user", "Hello")]})


@pytest.mark.parametrize("middleware", [_sums_up, _LooksFirst, _LooksAgain])
@pytest.mark.parametrize("tools", [[], [look_up_order]], ids=["no tools", "a tool"])
def test_what_a_middleware_asks_a_model_is_not_the_agent(platform, middleware, tools):
    agent = create_agent(gpt(), tools=tools, system_prompt=SYSTEM, middleware=[middleware()])
    in_ci = platform.ci(agent)
    talk = [("user", "one"), ("ai", "two"), ("user", "three"), ("ai", "four"), ("user", "five")]
    platform.versions.clear()
    new_process()
    agent.invoke({"messages": talk}, config={"callbacks": [lc.CallbackHandler(agent_name="support-agent")]})
    assert {body["model"] for body in ASKED} == {"gpt-4o", "gpt-4o-mini"}
    assert [recorded(v) for v in platform.versions] == [recorded(in_ci)]
    assert recorded(in_ci)["model"]["default"]["model"] == "gpt-4o-mini" and len(recorded(in_ci).get("tool", {})) == len(tools)


def test_what_a_hook_of_create_react_agent_asks_is_not_the_agent(platform):
    shorten = gpt("gpt-4o")
    agent = create_react_agent(gpt(), [], prompt=SYSTEM, pre_model_hook=lambda state: {
        "llm_input_messages": [shorten.invoke([("system", "Shorten it."), *state["messages"]]), *state["messages"]]})
    in_ci, (in_production,) = platform.ci(agent), platform.production(agent)
    assert {body["model"] for body in ASKED} == {"gpt-4o", "gpt-4o-mini"}
    assert recorded(in_ci) == recorded(in_production)
    assert recorded(in_ci)["model"]["default"]["model"] == "gpt-4o-mini"


def test_a_saved_agent_asked_through_a_tool_does_not_take_the_run_over(platform):
    """A run is filed under the agent that started it."""
    researcher = _with_agent_config("researcher", "You research.", [refund_order], gpt("gpt-4o"))

    @tool
    def ask_researcher(question: str) -> str:
        """Ask the researcher."""
        return researcher.invoke({"messages": [{"role": "user", "content": question}]})["messages"][-1].text

    agent = create_agent(gpt(), tools=[ask_researcher], system_prompt=SYSTEM)
    in_ci = platform.ci(agent)
    for one_process in (True, False):
        versions = platform.production(agent, "CALL ask_researcher", "Hello", one_process=one_process)
        assert {v.agent_name for v in versions} == {"support-agent"}
        assert {v.manifest_hash for v in versions} == {in_ci.manifest_hash}


def test_two_saved_agents_in_one_graph_keep_their_parts_apart(platform):
    """The run is filed under the first. What the second is made of is versioned under its own name."""
    graph = StateGraph(MessagesState)
    graph.add_node("orders", _with_agent_config(tools=[look_up_order]))
    graph.add_node("refunds", _with_agent_config("refunds-agent", "You refund orders.", [refund_order], gpt("gpt-4o")))
    graph.add_edge(START, "orders")
    graph.add_edge("orders", "refunds")
    agent = graph.compile()
    in_ci, (version,) = platform.ci(agent), platform.production(agent)
    assert version.agent_name == "support-agent" and version.manifest_hash == in_ci.manifest_hash
    assert sorted(recorded(version)["tool"]) == ["look_up_order"]
    assert recorded(version)["prompt"]["system"]["content"] == SAVED


def test_a_run_that_fails_before_the_model_is_asked_is_still_the_same_agent(platform):
    class Guard(AgentMiddleware):
        def before_agent(self, state, runtime):
            if "password" in state["messages"][-1].content:
                raise PermissionError("not about passwords")

    agent = create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM, middleware=[Guard()])
    platform.production(agent, "Hello")
    with pytest.raises(PermissionError):
        agent.invoke({"messages": [("user", "my password")]}, config={"callbacks": [lc.CallbackHandler(agent_name="support-agent")]})
    assert len(platform.versions) == 1


def test_a_tool_edited_in_a_running_notebook_is_a_new_version(platform):
    platform.production(AGENTS["OpenAI"](), "Hello")
    handler = lc.CallbackHandler(agent_name="support-agent")
    create_agent(gpt(), tools=[look_up_by_email, refund_order], system_prompt=SYSTEM).invoke(
        {"messages": [("user", "Hello")]}, config={"callbacks": [handler]})
    first, second = platform.versions
    assert sorted(recorded(first)["tool"]["look_up_order"]["parameters"]["properties"]) == ["detailed", "order_id"]
    assert sorted(recorded(second)["tool"]["look_up_order"]["parameters"]["properties"]) == ["email", "order_id"]


def test_an_agent_name_per_customer_does_not_fill_the_memory(platform, monkeypatch):
    monkeypatch.setattr("decimalai.schema.manifest.MOST_AGENTS", 2)
    agent = create_agent(gpt(), tools=TOOLS, system_prompt=SYSTEM)
    for customer in ("ann", "bob", "ann", "cem", "ann", "bob"):
        agent.invoke({"messages": [("user", "Hello")]}, config={"callbacks": [lc.CallbackHandler(agent_name=customer)]})
    assert list(lc._seen_agents) == ["ann", "bob"]  # the two seen last
    assert [version.agent_name for version in platform.versions] == ["ann", "bob", "cem"]  # nobody got another version


def test_tool_names_made_up_for_each_request_do_not_make_an_endless_version(platform):
    """``fetch_4711`` and the like: each new name is a new version, and would hold every name before it."""
    for n in range(MOST_TOOLS + 20):
        run = lc._RunState(uuid4())
        run.own_call, run.offered_tools = 3, {f"fetch_{n}": {"name": f"fetch_{n}"}}
        tools, *_ = lc._made_of("support-agent", run)
    assert len(tools) == MOST_TOOLS


def test_a_tool_no_model_was_offered_counts_when_it_is_called(platform):
    """A pipeline that calls its tools itself has no other way to show them."""
    pipeline = RunnableLambda(lambda x: look_up_order.invoke({"order_id": "4312"}))
    (version,) = platform.production(pipeline)
    assert sorted(recorded(version)["tool"]) == ["look_up_order"]


def test_decimalais_own_tool_is_never_part_of_the_agent(platform):
    """It comes and goes with the skills an agent has, which are versioned themselves."""
    @tool
    def load_skill(name: str) -> str:
        """Load a skill."""
        return "…"

    agent = create_agent(gpt(), tools=[*TOOLS, load_skill], system_prompt=SYSTEM)
    versions = platform.production(agent, "Hello", "CALL load_skill")
    assert [sorted(recorded(v)["tool"]) for v in (platform.ci(agent), *versions)] == [["look_up_order", "refund_order"]] * 3
    alone = RunnableLambda(lambda x: load_skill.invoke({"name": "refunds"}))
    assert all("tool" not in recorded(v) for v in platform.production(alone))
