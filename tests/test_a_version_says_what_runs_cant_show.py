"""A version registered by a run names the kinds of parts it may not hold all of.

A run shows what its framework lets it see. Traced by hand, it shows the tools it called and never the
prompt; Pydantic AI shows every tool and no prompt; LlamaIndex shows the model. Up to 0.31 the version
didn't say so, and what it lacked read as removed: an agent nobody had touched was told "look_up_order
removed, your traces will break" when it was started again and asked something else first, and each of its
pull requests "prompt added".

The platform compares only what both versions say they would have shown (``not_shown``).
"""

from __future__ import annotations

import contextvars
from typing import Any, List

import pytest

import decimalai
import decimalai._config as cfg
import decimalai.decorators as decorators

import tests.test_a_run_goes_under_the_version_it_ran as harness
from tests.test_a_version_registered_by_hand_holds import AGENT, FRAMEWORKS, TOOL, Platform, parts

EVERY_KIND = {"tools", "model", "prompt", "subagents", "skills", "guardrails", "output_schema", "context_config", "workflow",
              "behavioral_policy", "environment"}


def shown(version: Any) -> List[str]:
    """The kinds of parts it says it holds all of."""
    missing = version.component_summary_json["not_shown"]
    assert set(missing) < EVERY_KIND and len(set(missing)) == len(missing)
    return sorted(EVERY_KIND - set(missing))


@pytest.fixture
def platform(monkeypatch, tmp_path) -> Platform:
    monkeypatch.setattr(decorators, "_registered_tools", {})
    return harness.connected(Platform(), monkeypatch, tmp_path)


#: One question to an agent with a model, and a system prompt where the framework shows one. No tools.
A_QUESTION = {
    "start_trace": ["model", "skills"],  # it reads the project's skill folders
    "LangChain": ["model", "output_schema", "prompt"],
    "Google ADK": ["model", "prompt", "subagents", "tools"],
    "LlamaIndex": ["model"],
    "OpenAI Agents": ["model"],
    "Claude Agent SDK": ["model", "prompt"],
    "OpenTelemetry": ["model"],
}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_each_framework_says_what_it_cant_see(monkeypatch, platform, framework):
    FRAMEWORKS[framework](monkeypatch)("model-one")
    version = platform.last_version()
    assert shown(version) == A_QUESTION[framework]
    assert {"model"} <= set(parts(version)) <= {"model", "prompt"}


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_what_somebody_wrote_down_is_whole(monkeypatch, platform, framework):
    decimalai.register_manifest("support", tools=[TOOL], prompts={"system": "You help."}, guardrails=[{"name": "no_pii"}])
    (by_hand,) = platform.asked
    assert "not_shown" not in by_hand.component_summary_json
    FRAMEWORKS[framework](monkeypatch)("model-one")
    assert shown(platform.last_version()) == sorted({*A_QUESTION[framework], "tools", "prompt", "guardrails"})


def test_it_is_the_same_version_all_the_same(platform):
    """What a run can't show says nothing about the agent, so it has no part in what a version is recognised by."""
    whole, partly = (cfg.version_of("support", shows=shows, **AGENT) for shows in (["tools", "skills"], []))
    assert whole.manifest_hash == partly.manifest_hash
    assert (len(shown(whole)), len(shown(partly))) == (4, 2)


def test_the_check_on_a_pull_request_says_it_in_its_own_words(platform, tmp_path):
    """`not_recorded` is what CI couldn't read or wasn't told. The platform must know the two apart: what a pull
    request says of a version is not merged yet."""
    decimalai.flush_manifest_for_ci("support", output_path=str(tmp_path / "id.txt"), **AGENT)
    (in_ci,) = platform.asked
    assert "not_shown" not in in_ci.component_summary_json
    assert set(in_ci.component_summary_json["not_recorded"]) == EVERY_KIND - {"tools", "model", "prompt"}


# ── the tools: all of them, or those that were called ──────────────────────────────────────────────


def _by_hand(*called: str, **trace: Any) -> None:
    with decimalai.start_trace(agent_name="support", **trace) as run:
        run.log_llm_call(model="model-one", input=[{"role": "user", "content": "Hi"}], output={"content": "Hello"})
        for name in called:
            run.log_tool_call(name=name, input={}, output="x")


def test_the_tools_a_run_called_are_not_all_of_them(monkeypatch, platform):
    harness.FRAMEWORKS["start_trace"](monkeypatch)
    _by_hand("look_up_order")
    assert parts(platform.last_version())["tool"] == ["look_up_order"] and "tools" not in shown(platform.last_version())


def test_the_tools_a_program_decorates_are(monkeypatch, platform):
    harness.FRAMEWORKS["start_trace"](monkeypatch)

    @decimalai.tool
    def look_up_order(order_id: str) -> str:
        """Look up an order."""

    @decimalai.tool
    def refund_order(order_id: str) -> str:
        """Refund an order."""

    _by_hand("look_up_order")
    assert parts(platform.last_version())["tool"] == ["look_up_order", "refund_order"]
    assert "tools" in shown(platform.last_version())
    _by_hand("search")  # so some aren't decorated, and there may be more
    assert "tools" not in shown(platform.last_version())


def test_the_tools_a_model_was_offered_are(platform):
    pytest.importorskip("opentelemetry.sdk.trace")
    from decimalai.otel import DecimalSpanExporter
    from tests.test_a_version_holds_the_tools_offered import ROOT, _call, _tool_run

    DecimalSpanExporter(agent_name="support")._finalize_trace(1, [ROOT, _call(2, 1), _tool_run(3, 1, "look_up_order")])
    assert "tools" not in shown(platform.last_version())
    DecimalSpanExporter(agent_name="support")._finalize_trace(1, [ROOT, _call(2, 1, "look_up_order", "refund_order")])
    assert parts(platform.last_version())["tool"] == ["look_up_order", "refund_order"]
    assert "tools" in shown(platform.last_version())


# ── the skills in a project's folders ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("there", [True, False])
@pytest.mark.parametrize("how", ["start_trace", "otel.instrument"])
def test_a_project_without_skills_says_so(monkeypatch, platform, tmp_path, how, there):
    """These two read the folders. When the last skill is taken out of them, it is gone."""
    folder = tmp_path / "skills" / "refunds"
    folder.parent.mkdir()
    if there:
        folder.mkdir()
        (folder / "SKILL.md").write_text("---\nname: refunds\ndescription: How to refund\n---\nAsk for the order first.\n")
    if how == "start_trace":
        harness.FRAMEWORKS["start_trace"](monkeypatch)
        _by_hand(skill_dirs=[str(folder.parent)])
    else:
        pytest.importorskip("opentelemetry.sdk.trace")
        import decimalai.otel as otel
        from opentelemetry import trace
        from tests.test_a_version_holds_the_tools_offered import ROOT, _call

        made: List[Any] = []
        exporter = otel.DecimalSpanExporter
        monkeypatch.setattr(otel, "DecimalSpanExporter", lambda **said: made.append(exporter(**said)) or made[0])
        # What it sets up is for the whole process, so for every test after this one.
        monkeypatch.setattr(trace, "set_tracer_provider", lambda provider: None)
        monkeypatch.setattr(otel, "_register_flush_atexit", lambda provider: None)
        monkeypatch.setattr(otel, "_installed_providers", [])
        contextvars.copy_context().run(otel.instrument, agent_name="support", skill_dirs=[str(folder.parent)])
        made[0]._finalize_trace(1, [ROOT, _call(2, 1)])
    version = platform.last_version()
    assert parts(version).get("skill", []) == ["refunds"][:there]
    assert "skills" in shown(version)


# ── what one framework's agent can leave open ──────────────────────────────────────────────────────


def test_adks_sub_agents_and_toolsets_hold_tools_of_their_own():
    pytest.importorskip("google.adk")
    from google.adk.agents import LlmAgent, SequentialAgent
    from google.adk.tools.base_toolset import BaseToolset

    from decimalai.adk import _introspect_agent

    def look_up_order(order_id: str) -> str:
        """Look up an order."""

    class Toolset(BaseToolset):
        async def get_tools(self, readonly_context: Any = None) -> List[Any]:
            return []

        async def close(self) -> None: ...

    def shows(**settings: Any) -> List[str]:
        return sorted(_introspect_agent(LlmAgent(name="support", model="gemini-3.5-flash", **settings))["shows"])

    helper = LlmAgent(name="helper", model="gemini-3.5-flash")
    assert shows(tools=[look_up_order]) == ["prompt", "subagents", "tools"]
    assert shows(tools=[look_up_order, Toolset()]) == ["prompt", "subagents"]
    assert shows(tools=[look_up_order], sub_agents=[helper]) == ["prompt", "subagents"]
    assert shows(instruction=lambda context: "written for each question") == ["subagents", "tools"]
    assert shows(static_instruction="Kept in the cache.") == ["subagents", "tools"]
    assert _introspect_agent(SequentialAgent(name="line", sub_agents=[LlmAgent(name="first", model="gemini-3.5-flash")]))["shows"] == [
        "subagents"]


@pytest.mark.parametrize("options, whole", [
    (None, []),
    ({}, ["prompt"]),
    ({"system_prompt": {"type": "preset", "preset": "claude_code"}}, []),
    ({"allowed_tools": ["Read", "Bash"]}, ["prompt", "tools"]),
])
def test_what_the_claude_agent_sdk_is_told(options, whole):
    from types import SimpleNamespace

    from decimalai.claude_agent_sdk import _build_manifest

    state = SimpleNamespace(options=SimpleNamespace(**options) if options is not None else None, init_data=None, config_run=None)
    assert sorted(_build_manifest(state)["shows"]) == whole


def test_the_claude_agent_sdks_first_message_lists_the_tools():
    from types import SimpleNamespace

    from decimalai.claude_agent_sdk import _build_manifest

    state = SimpleNamespace(options=None, init_data={"tools": ["Read", "Bash"], "model": "claude-haiku-5-5"}, config_run=None)
    assert _build_manifest(state)["shows"] == ["tools"]
