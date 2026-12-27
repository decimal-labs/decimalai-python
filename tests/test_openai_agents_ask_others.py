"""An OpenAI Agents run that asks other agents on the way is still a run of the agent it was given to.

An agent can offer another as a tool, have one behind a guardrail, or hand the conversation over. Up to
0.31 the first agent to END gave the run its name and the last model to answer gave it its answer. So a run
whose guardrail is an agent was filed under that agent, and stored the guardrail's verdict as what the
customer was told. The helpers' tools were listed as the agent's own, which made another version of it
each time a run asked one.

Everything here is the real Agents SDK, asked over a stand-in for OpenAI's API.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections import OrderedDict
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

agents = pytest.importorskip("agents")
httpx2 = pytest.importorskip("httpx2")

import openai  # noqa: E402
from agents import Agent, GuardrailFunctionOutput, Runner, function_tool, handoff  # noqa: E402
from agents.tracing import get_trace_provider, set_trace_processors, trace  # noqa: E402

import decimalai._agent_binding as binding  # noqa: E402
import decimalai._config as cfg  # noqa: E402
import decimalai.openai_agents as oa  # noqa: E402
from decimalai._config import DecimalConfig  # noqa: E402
from decimalai.schema.manifest import ManifestTracker  # noqa: E402

QUESTION = "Where is order 4312?"
SAYS = {"SUPPORT": "It is on its way.", "RESEARCHER": "Found it.", "CHECKER": '{"fine": true}', "BILLING": "Refunded."}
CALLS = {"SUPPORT researches": "ask_researcher", "SUPPORT hands over": "transfer_to_billing", "RESEARCHER": "search", "BILLING": "refund"}


@function_tool
def look_up_order(order_id: str) -> str:
    """Look up an order."""
    return "on its way"


@function_tool
def search(text: str) -> str:
    """Search the shop."""
    return "found"


@function_tool
def refund(order_id: str) -> str:
    """Refund an order."""
    return "done"


class OpenAI:
    """Answers as the agent whose instructions it is sent, after calling the tool that agent calls."""

    def __init__(self) -> None:
        self.slow: Optional[str] = None  # whose answer takes a moment
        self.fails: Optional[str] = None  # whose model doesn't exist
        self._ids = itertools.count()

    async def __call__(self, request: Any) -> Any:
        body = json.loads(request.content)
        chat = "messages" in body
        items = body["messages"] if chat else body["input"]
        items = [{"role": "user", "content": items}] if isinstance(items, str) else items
        who = body.get("instructions") or next(m["content"] for m in items if m.get("role") in ("system", "developer"))
        if who.split()[0] == self.slow:
            await asyncio.sleep(0.05)
        if who.split()[0] == self.fails:
            return httpx2.Response(400, json={"error": {"message": f"no model for the {who.lower()}"}})
        done = any(item.get("role") == "tool" or item.get("type") == "function_call_output" for item in items)
        tool = None if done and not who.startswith("BILLING") else CALLS.get(who)
        if who.startswith("BILLING") and "refund" in str(items):  # it is handed the conversation, calls included
            tool = None
        says, n = SAYS[who.split()[0]], next(self._ids)
        arguments = json.dumps({"ask_researcher": {"input": "find it"}, "search": {"text": "it"}, "refund": {"order_id": "1"}}.get(tool, {}))
        if chat:
            calls = [{"id": f"call_{n}", "type": "function", "function": {"name": tool, "arguments": arguments}}]
            message = {"role": "assistant", "content": None if tool else says, **({"tool_calls": calls} if tool else {})}
            return httpx2.Response(200, json={
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        output = [{"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "name": tool, "arguments": arguments,
                   "status": "completed"}] if tool else [
            {"type": "message", "id": f"msg_{n}", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": says, "annotations": []}]}]
        return httpx2.Response(200, json={
            "id": f"resp_{n}", "object": "response", "created_at": 0, "model": body["model"], "status": "completed",
            "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}})


class World:
    """The app's process, and what DecimalAI is sent from it."""

    def __init__(self, api: str) -> None:
        self.api, self.openai = api, OpenAI()
        self.versions: List[Any] = []
        self.runs: List[Any] = []

    def register_manifest(self, snapshot: Any) -> Dict[str, Any]:
        self.versions.append(snapshot)
        return {"manifest_id": f"{snapshot.agent_name}@{snapshot.manifest_hash[:12]}", "status": "ok"}

    def model(self, name: str) -> Any:
        client = openai.AsyncOpenAI(api_key="x", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.openai)))
        kind = {"responses": agents.OpenAIResponsesModel, "chat": agents.OpenAIChatCompletionsModel}[self.api]
        return kind(model=name, openai_client=client)

    def support(self, kind: str = "answers", instructions: Any = None, tools: Any = (), over: Any = lambda agent: agent) -> Any:
        """The agent of the app, which asks another one in the way `kind` says."""
        researcher = Agent(name="researcher", instructions="RESEARCHER", tools=[search], model=self.model("gpt-research"))
        checker = Agent(name="checker", instructions="CHECKER", tools=[search], model=self.model("gpt-check"))
        billing = Agent(name="billing", instructions="BILLING", tools=[refund], model=self.model("gpt-billing"))

        async def check(context: Any, agent: Any, what: Any) -> Any:
            await Runner.run(checker, f"Is this about an order? {what}")
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        return Agent(
            name="support", instructions=instructions or (f"SUPPORT {kind}" if f"SUPPORT {kind}" in CALLS else "SUPPORT"),
            tools=[look_up_order, researcher.as_tool("ask_researcher", "Asks a researcher."), *tools], handoffs=[over(billing)],
            model=self.model("gpt-support"),
            input_guardrails=[agents.InputGuardrail(check)] if kind == "checks the question" else [],
            output_guardrails=[agents.OutputGuardrail(check)] if kind == "checks the answer" else [])

    def starts(self, agent: Any = None) -> None:
        """A new process. With `agent`, one that calls `instrument(agent=...)`."""
        for name in ("_manifest_ids", "_manifest_hashes", "_declared"):
            getattr(oa, name).clear()
        set_trace_processors([oa.DecimalTracingProcessor()])
        if agent is not None:
            oa._register_manifest_from_agent(agent, None)

    def run(self, agent: Any) -> Any:
        asyncio.run(Runner.run(agent, QUESTION))
        return self.runs[-1]

    def last_version(self) -> Any:
        return next(v for v in reversed(self.versions) if f"{v.agent_name}@{v.manifest_hash[:12]}" == self.runs[-1].manifest_id)


@pytest.fixture(params=["responses", "chat"])
def world(request, monkeypatch) -> World:
    here = World(request.param)
    client = MagicMock()
    client.register_manifest.side_effect = here.register_manifest
    client.list_manifests.return_value = {"manifests": []}
    client.get_agent_prompt.side_effect = lambda name, version=None: {
        "agent_name": name, "system_prompt": {"support": "SUPPORT hands over", "billing": "BILLING"}[name],
        "version_number": 1, "content_hash": "h" * 64}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url="http://127.0.0.1:9", enabled=True))
    monkeypatch.setattr(cfg, "_client", client)
    monkeypatch.setattr(cfg, "submit_trace", lambda _, run: here.runs.append(run))
    for name, value in (("_manifest_ids", {}), ("_manifest_hashes", {}), ("_declared", {}), ("_manifest_tracker", ManifestTracker()),
                        ("_run_rails", OrderedDict()), ("_skill_router_singleton", None)):
        monkeypatch.setattr(oa, name, value)
    monkeypatch.setattr(oa, "_get_skill_router", lambda: None)
    monkeypatch.setattr(binding, "_in_background", lambda fn, *args: fn(*args))
    before = list(get_trace_provider()._multi_processor._processors)
    yield here
    set_trace_processors(before)


def made_of(version: Any) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {}
    for part in version.components:
        found.setdefault(part.component_type, []).append(part.component_name)
    return {kind: sorted(names) for kind, names in found.items()}


def models(version: Any) -> List[str]:
    return [part.schema_json["model"] for part in version.components if part.component_type == "model"]


ASKS = ["answers", "researches", "checks the question", "checks the answer"]
OWN = {"tool": ["ask_researcher", "look_up_order"], "subagent": ["billing"], "model": ["default"]}


@pytest.mark.parametrize("kind", ASKS)
def test_a_run_is_the_agents_whomever_it_asks(world, kind):
    world.starts()
    run = world.run(world.support(kind))
    assert run.agent_name == "support"
    assert (run.user_input_preview, run.final_output) == (QUESTION, SAYS["SUPPORT"])
    assert run.final_output_preview == SAYS["SUPPORT"]
    assert made_of(world.last_version()) == OWN and models(world.last_version()) == ["gpt-support"]


@pytest.mark.parametrize("first", ["SUPPORT", "CHECKER"])
def test_whichever_model_answers_first(world, first):
    """The check of the question runs beside the agent."""
    world.openai.slow = {"SUPPORT": "CHECKER", "CHECKER": "SUPPORT"}[first]
    world.starts()
    run = world.run(world.support("checks the question"))
    assert (run.agent_name, run.user_input_preview, run.final_output) == ("support", QUESTION, SAYS["SUPPORT"])
    assert models(world.last_version()) == ["gpt-support"]


def test_the_agent_a_run_is_handed_to_gives_its_answer(world):
    """There is one conversation, filed under the agent that started it."""
    world.starts()
    run = world.run(world.support("hands over"))
    assert (run.agent_name, run.user_input_preview, run.final_output) == ("support", QUESTION, SAYS["BILLING"])
    assert models(world.last_version()) == ["gpt-support"]


def test_a_helper_that_fails_does_not_fail_the_run_that_answered(world):
    """The agent is told that its tool failed, and goes on without."""
    world.openai.fails = "RESEARCHER"
    world.starts()
    run = world.run(world.support("researches"))
    assert (run.status.value, run.error_message, run.final_output) == ("success", None, SAYS["SUPPORT"])
    (step,) = [span for span in run.spans if span.name == "ask_researcher"]
    assert step.status.value == "error"


@pytest.mark.parametrize("fails", ["SUPPORT", "CHECKER", "BILLING"])
def test_a_run_that_failed_says_whose_model_failed(world, fails):
    """A guardrail that can't be asked ends the run, and so does the agent it was handed to."""
    world.openai.fails = fails
    world.starts()
    with pytest.raises(openai.BadRequestError):
        world.run(world.support({"CHECKER": "checks the question", "BILLING": "hands over"}.get(fails, "answers")))
    (run,) = world.runs
    assert (run.agent_name, run.status.value) == ("support", "error")
    assert f"no model for the {fails.lower()}" in run.error_message


@pytest.mark.parametrize("configured", [True, False], ids=["agent_config()", "tracing only"])
def test_a_run_whose_model_is_down_says_what_was_asked(world, configured):
    """With tracing only, the Responses model leaves nothing to read it from: the Agents SDK puts a request's
    input on its span once it is answered. If that case fails here, the SDK has begun to do it sooner: grade
    the conformance suite's C10b on this driver again (`failed_call_holds_its_input`)."""
    world.openai.fails = "SUPPORT"
    instructions = oa.agent_config("support").instructions if configured else None
    world.starts()
    with pytest.raises(openai.BadRequestError):
        world.run(world.support(instructions=instructions))
    (run,) = world.runs
    assert run.status.value == "error"
    assert run.user_input_preview == (QUESTION if configured or world.api == "chat" else None)


def test_an_agent_run_inside_the_apps_own_step_is_the_agent(world):
    """An app can wrap what it does in spans of its own, a function's included."""
    world.starts()
    with trace("the app"):
        with agents.function_span("handle_request"):
            asyncio.run(Runner.run(world.support(), QUESTION))
    (run,) = world.runs
    assert (run.agent_name, run.final_output) == ("support", SAYS["SUPPORT"])
    assert made_of(world.last_version()) == OWN


@pytest.mark.parametrize("over", [lambda agent: agent, handoff], ids=["the agent", "handoff(agent)"])
def test_an_agent_has_one_version_whomever_its_runs_ask(world, over):
    """`instrument(agent=...)` is given the agent. Everyone it can hand over to is part of it from the start."""
    ran = set()
    for kind in [*ASKS, "hands over"]:
        agent = world.support(kind, over=over)
        agent.instructions = "SUPPORT"  # the same agent each time; what it does next is up to the question
        world.starts(agent)
        agent.instructions = world.support(kind).instructions
        world.run(agent)
        agent.instructions = "SUPPORT"
        ran.add(world.runs[-1].manifest_id)
    assert len(ran) == 1 and {f"{v.agent_name}@{v.manifest_hash[:12]}" for v in world.versions} == ran
    version = world.last_version()
    assert made_of(version) == {**OWN, "tool": ["ask_researcher", "look_up_order", "refund"], "prompt": ["system"]}
    (taken,) = [part.schema_json for part in version.components if part.component_name == "refund"]
    assert list(taken["parameters"]["properties"]) == ["order_id"]


def test_the_saved_prompt_and_model_are_those_of_the_agent_that_started(world):
    """Both agents take their instructions from DecimalAI. The run is one of the first."""
    support, billing = oa.agent_config("support"), oa.agent_config("billing")
    world.starts()
    other = Agent(name="money", instructions=billing.instructions, tools=[refund, *billing.tools], model=world.model("gpt-billing"))
    agent = Agent(name="desk", instructions=support.instructions, tools=[look_up_order, *support.tools], model=world.model("gpt-support"),
                  handoffs=[handoff(other, tool_name_override="transfer_to_billing")])
    run = world.run(agent)
    assert (run.agent_name, run.final_output) == ("support", SAYS["BILLING"])
    version = world.last_version()
    assert models(version) == ["gpt-support"]
    (prompt,) = [part.schema_json["content"] for part in version.components if part.component_type == "prompt"]
    assert prompt == "SUPPORT hands over"
