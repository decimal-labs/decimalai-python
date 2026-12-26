"""``RunConfig(trace_include_sensitive_data=False)`` keeps a run's texts out of DecimalAI too.

It is OpenAI's own switch for private conversations. Up to 0.31 the Agents SDK left the texts out of its
steps, and DecimalAI put two of them back from where it had seen them: what the customer asked, and the
agent's instructions. The question was sent to rank the agent's skills on as well.

Everything here is the real Agents SDK with a model that answers from a script. What is checked is the
bytes that leave the process.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

agents = pytest.importorskip("agents")
httpx2 = pytest.importorskip("httpx2")

import openai  # noqa: E402
from agents import Agent, RunConfig, Runner, function_tool  # noqa: E402
from agents.testing import ScriptedModel, assistant_message, function_call  # noqa: E402
from agents.tracing import trace  # noqa: E402

import decimalai._config as cfg  # noqa: E402
import decimalai.openai_agents as oa  # noqa: E402
from tests.test_openai_agents_phase1 import MENU, SKILL, _Router, sdk  # noqa: E402, F401
from tests.test_send_text import _Wire  # noqa: E402

ASKED, ANSWER, FOUND = "ASKED-IN-PRIVATE", "ANSWERED-IN-PRIVATE", "FOUND-IN-PRIVATE"
PRIVATE = RunConfig(trace_include_sensitive_data=False)
SWITCH = "OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA"


@function_tool
def look_up(what: str) -> str:
    """Look something up."""
    return FOUND


@pytest.fixture
def wire(sdk, monkeypatch) -> _Wire:  # noqa: F811
    monkeypatch.delenv(SWITCH, raising=False)
    wire = _Wire()
    monkeypatch.setattr(cfg, "_client", wire.client)
    monkeypatch.setattr(oa, "_skill_router_singleton", _Router())
    monkeypatch.setattr(cfg, "submit_trace", lambda client, run: client.ingest_trace(run))
    monkeypatch.setattr(wire.client, "get_agent_prompt", sdk.get_agent_prompt)
    return wire


def _openai(api: str) -> Any:
    """OpenAI's own model classes, which write each question and answer on their steps, over a stand-in."""
    def answers(request: Any) -> Any:
        body = json.loads(request.content)
        done = FOUND in json.dumps(body)
        arguments, usage = json.dumps({"what": ASKED}), {"total_tokens": 2}
        if api == "chat":
            call = {"id": "call_1", "type": "function", "function": {"name": "look_up", "arguments": arguments}}
            message = {"role": "assistant", "content": ANSWER} if done else {"role": "assistant", "content": None, "tool_calls": [call]}
            return httpx2.Response(200, json={
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop" if done else "tool_calls"}],
                "usage": {**usage, "prompt_tokens": 1, "completion_tokens": 1}})
        output = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                  "content": [{"type": "output_text", "text": ANSWER, "annotations": []}]} if done else {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "look_up", "arguments": arguments, "status": "completed"}
        return httpx2.Response(200, json={
            "id": "resp_1", "object": "response", "created_at": 0, "model": body["model"], "status": "completed",
            "instructions": body["instructions"], "output": [output], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {**usage, "input_tokens": 1, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}})

    client = openai.AsyncOpenAI(api_key="x", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answers)))
    return {"responses": agents.OpenAIResponsesModel, "chat": agents.OpenAIChatCompletionsModel}[api](
        model="gpt-x", openai_client=client)


def _agent(**settings: Any) -> Agent:
    config = oa.agent_config("support")
    model = ScriptedModel([[function_call("look_up", {"what": ASKED}, call_id="call_1")], [assistant_message(ANSWER)]])
    return Agent(name="support", instructions=config.instructions, tools=[look_up, *config.tools],
                 **{"model": model, **settings})


async def _streamed(agent: Agent, run_config: Any) -> None:
    async for _ in Runner.run_streamed(agent, ASKED, run_config=run_config).stream_events():
        pass


HOW = {
    "run": lambda agent, run_config: asyncio.run(Runner.run(agent, ASKED, run_config=run_config)),
    "run_sync": lambda agent, run_config: Runner.run_sync(agent, ASKED, run_config=run_config),
    "run_streamed": lambda agent, run_config: asyncio.run(_streamed(agent, run_config)),
}


def _says_nothing(wire: _Wire) -> dict:
    [run] = wire.bodies("/api/v1/traces")
    for text in (ASKED, ANSWER, FOUND, MENU):
        assert text not in wire.everything()
    assert [route["query"] for route in oa._skill_router_singleton.routes] == [None]
    return run


@pytest.mark.parametrize("how", HOW)
def test_a_private_run_is_recorded_without_its_texts(wire, how):
    HOW[how](_agent(), PRIVATE)
    run = _says_nothing(wire)
    assert (run["agent_name"], run["status"]) == ("support", "success")
    assert run["skills_offered_in_prompt"] == [SKILL]
    assert "look_up" in [span["name"] for span in run["spans"]]


@pytest.mark.parametrize("how", HOW)
def test_any_other_run_keeps_them(wire, how):
    HOW[how](_agent(), None)
    [run] = wire.bodies("/api/v1/traces")
    assert run["user_input_preview"] == ASKED and FOUND in str(run["spans"])
    assert [route["query"] for route in oa._skill_router_singleton.routes] == [ASKED]


@pytest.mark.parametrize("api", ["responses", "chat"])
@pytest.mark.parametrize("private", [True, False])
def test_the_model_steps_of_both_apis(wire, api, private):
    HOW["run"](_agent(model=_openai(api)), PRIVATE if private else None)
    run = _says_nothing(wire) if private else wire.bodies("/api/v1/traces")[0]
    assert len(run["llm_calls"]) == 2
    assert run["final_output"] == (None if private else ANSWER)
    assert (MENU in json.dumps(run["llm_calls"], ensure_ascii=False).replace("\\n", "\n")) is not private


def test_the_environment_switches_it_for_every_run_that_says_nothing(wire, monkeypatch):
    monkeypatch.setenv(SWITCH, "false")
    HOW["run"](_agent(), None)
    _says_nothing(wire)


def test_a_run_can_ask_for_its_texts_all_the_same(wire, monkeypatch):
    monkeypatch.setenv(SWITCH, "false")
    HOW["run"](_agent(), RunConfig(trace_include_sensitive_data=True))
    [run] = wire.bodies("/api/v1/traces")
    assert run["user_input_preview"] == ASKED


def test_a_private_run_in_a_trace_the_program_opened(wire):
    agent = _agent()
    with trace("the app"):
        HOW["run"](agent, PRIVATE)
    _says_nothing(wire)


def test_a_private_run_that_failed(wire):
    with pytest.raises(RuntimeError):
        HOW["run"](_agent(model=ScriptedModel([RuntimeError(f"no answer to {ASKED}")])), PRIVATE)
    assert _says_nothing(wire)["status"] == "error"


def test_two_runs_at_once_each_keep_to_their_own_settings(wire):
    async def both() -> None:
        await asyncio.gather(Runner.run(_agent(), ASKED, run_config=PRIVATE), Runner.run(_agent(), "out loud"))

    asyncio.run(both())
    assert sorted(str(run["user_input_preview"]) for run in wire.bodies("/api/v1/traces")) == ["None", "out loud"]
    assert ASKED not in [route["query"] for route in oa._skill_router_singleton.routes]


@pytest.mark.parametrize("api", ["responses", "chat"])
def test_the_steps_tell_when_the_settings_cannot_be_read(wire, monkeypatch, api):
    """Should a later Agents SDK hold them elsewhere, the first tests here fail and this still holds."""
    monkeypatch.setattr(oa, "_FRAMES_TO_THE_RUNNER", 0)
    HOW["run"](_agent(model=_openai(api)), PRIVATE)
    [run] = wire.bodies("/api/v1/traces")
    assert run["user_input_preview"] is None and ASKED not in str(run) and ANSWER not in str(run)


def test_the_run_in_the_process_keeps_what_its_steps_show(wire, monkeypatch):
    """As under ``init(send_text=False)``: the texts go as the run is sent, and a copy of it stays private."""
    seen = []
    monkeypatch.setattr(cfg, "submit_trace", lambda client, run: seen.append(run))
    HOW["run"](_agent(), PRIVATE)
    [run] = seen
    assert run._keeps_text_out and run.model_copy()._keeps_text_out
