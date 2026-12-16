"""``run(skills=[...])``: a run whose skills are picked in code, for agents that read private text.

A document reader knows which skill a document needs before it reads it (a 10-K gets the
10-K skill), and the document is the run's "message". So such a run must not be ranked on
its message (that sends the text to DecimalAI) and must not hand the model a tool to pick
skills with (that spends a turn choosing). These pin both, for the framework-neutral
``decimalai.agent_config`` and for ``decimalai.anthropic.agent_config``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import decimalai
import decimalai._agent as agent_mod
import decimalai._agent_binding as binding
import decimalai.skill_router as sr
from decimalai._agent import SavedPrompt
from decimalai._agent_binding import named_skill_list
from decimalai.skill_router import LOAD_SKILL_PROMPT_HINT, SkillRouter
from tests.test_agent_binding import BODIES, FakePlatform

BASE = "http://named-skills.test"
DOCUMENT = "ACME CORP FORM 10-K. Item 7. Management's discussion: revenue fell 12%."


class PrivatePlatform(FakePlatform):
    """FakePlatform that keeps each request's body, 404s an unknown skill, and can lose its bodies."""

    def __init__(self):
        super().__init__()
        self.bodies_down = False
        self.sent: list = []

    def request(self, method, path, json=None, params=None, **kwargs):
        self.sent.append((method, path, dict(params or {}), json))
        if path.startswith("/api/v1/skills/") and path.endswith("/body"):
            if self.bodies_down:
                raise sr.SkillRouterError("transport error: timed out")
            if path.split("/")[-2] not in BODIES:
                raise sr.SkillRouterError("HTTP 404", status_code=404)
        return super().request(method, path, json=json, params=params, **kwargs)

    def routing_calls(self):
        return [s for s in self.sent if s[1] in ("/api/v1/skills/menu", "/api/v1/skills/route")]

    def anything_carries(self, text):
        return any(text in repr(s) for s in self.sent)


@pytest.fixture
def platform(monkeypatch):
    import decimalai._config as cfg
    from decimalai._config import DecimalConfig

    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url=BASE, enabled=True))
    monkeypatch.setattr(cfg, "_client", MagicMock())
    monkeypatch.setattr(binding, "_in_background", lambda fn, *args: fn(*args))
    fake = PrivatePlatform()
    router = SkillRouter(api_key="dai_sk_test", base_url=BASE, inject_body=False)
    monkeypatch.setattr(router, "_request", fake.request)
    monkeypatch.setattr(agent_mod, "_skill_router_singleton", router)
    fake.router = router
    fake.saved = SavedPrompt(agent_name="support", system_prompt="Read the filing for {{reader}}.",
                             version_number=4, content_hash="c" * 64)
    monkeypatch.setattr(agent_mod, "read_prompt", lambda name, **kwargs: fake.saved)
    fake.records = []
    monkeypatch.setattr(agent_mod, "_record_turn", lambda fields: fake.records.append(fields) or True)
    return fake


VALUES = {"reader": "the analyst"}


# ── the framework-neutral agent_config ───────────────────────


def test_named_skills_go_whole_into_the_instructions_with_no_tool_and_no_routing(platform):
    support = decimalai.agent_config("support")
    run = support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"])

    assert run.system == ("Read the filing for the analyst.\n\n"
                          f"## Skill: damaged-item\n\n{BODIES['damaged-item']}")
    assert LOAD_SKILL_PROMPT_HINT not in run.system and "Available Skills" not in run.system
    assert run.tool_spec is None
    assert platform.routing_calls() == [], "a named run is never ranked"
    assert not platform.anything_carries("ACME"), "the document went nowhere"
    body_calls = [s for s in platform.sent if s[1] == "/api/v1/skills/damaged-item/body"]
    assert len(body_calls) == 1 and body_calls[0][2]["agent_name"] == "support", (
        "fetched as this agent, so the version pinned on it is the one served")


def test_a_named_run_records_its_skills_as_delivered_with_their_versions(platform):
    support = decimalai.agent_config("support")
    support.run(DOCUMENT, variables=VALUES, skills=["damaged-item", "order-support"])

    record = platform.records[-1]
    assert record["offered"] == ["damaged-item", "order-support"]
    assert record["delivered"] == ["damaged-item", "order-support"]
    assert [v["name"] for v in record["delivered_versions"]] == ["damaged-item", "order-support"]
    assert all(v["hash"] and v["version_id"] for v in record["delivered_versions"])
    assert record["routing_id"] is None


def test_a_named_run_offers_the_model_no_way_to_load_another_skill(platform):
    support = decimalai.agent_config("support")
    run = support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"])
    before = len(platform.sent)
    answer = run.load_skill("order-support")
    assert "chosen for it" in answer
    assert len(platform.sent) == before, "nothing fetched"


def test_an_empty_list_is_a_run_with_no_skills_and_no_requests(platform):
    support = decimalai.agent_config("support")
    run = support.run(DOCUMENT, variables=VALUES, skills=[])
    assert run.system == "Read the filing for the analyst."
    assert platform.sent == []


def test_a_name_decimalai_has_no_skill_by_raises_before_any_model_call(platform):
    support = decimalai.agent_config("support")
    with pytest.raises(ValueError, match="'read-10-k'"):
        support.run(DOCUMENT, variables=VALUES, skills=["read-10-k"])


def test_a_skill_decimalai_cannot_serve_now_leaves_the_run_without_it_and_says_so(platform):
    support = decimalai.agent_config("support")
    platform.bodies_down = True
    run = support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"])
    assert run.system == "Read the filing for the analyst."
    assert "damaged-item (transport)" in platform.records[-1]["prompt"]["skills_unavailable"]

    strict = decimalai.agent_config("support", on_unavailable="fail")
    with pytest.raises(RuntimeError, match="unavailable"):
        strict.run(DOCUMENT, variables=VALUES, skills=["damaged-item"])


def test_routed_runs_are_unchanged_beside_named_ones(platform):
    support = decimalai.agent_config("support")
    support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"])
    routed = support.run("My keyboard arrived cracked.", variables=VALUES)
    assert routed.tool_spec is not None and routed.system.endswith(LOAD_SKILL_PROMPT_HINT)
    assert len(platform.routing_calls()) == 1


@pytest.mark.parametrize("bad", ["damaged-item", [""], [None], {"damaged-item"}])
def test_skills_takes_a_list_of_names(bad):
    with pytest.raises(ValueError, match="skills="):
        named_skill_list(bad)


def test_named_skill_list_keeps_order_once_each():
    assert named_skill_list(None) is None
    assert named_skill_list([]) == []
    assert named_skill_list(["b", " a ", "b"]) == ["b", "a"]


def test_skills_cannot_be_combined_with_an_evaluation_run(platform):
    support = decimalai.agent_config("support")
    with pytest.raises(ValueError, match="can't be combined"):
        support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"], prompt_version=3)
    with pytest.raises(ValueError, match="can't be combined"):
        support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"], exclude_skills=["order-support"])


# ── decimalai.anthropic ─────────────────────────────────────


@pytest.fixture
def claude_platform(platform, monkeypatch):
    pytest.importorskip("anthropic")
    import decimalai.anthropic as da

    monkeypatch.setattr(da, "_tracing_turned_on", True)
    monkeypatch.setattr(da, "_skill_router_singleton", platform.router)
    return platform


def test_an_anthropic_run_with_named_skills_has_their_text_and_no_tools(claude_platform):
    from decimalai.anthropic import agent_config

    support = agent_config("support")
    with support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"]) as run:
        system = run.system
        assert run.tools == [] and run.tool_params == []
    assert system[0]["text"] == "Read the filing for the analyst."
    assert system[-1]["text"] == f"\n\n## Skill: damaged-item\n\n{BODIES['damaged-item']}"
    assert system[-1]["cache_control"] == {"type": "ephemeral"}
    assert claude_platform.routing_calls() == []
    assert not claude_platform.anything_carries("ACME")


def test_an_anthropic_run_names_its_skills_without_a_message(claude_platform):
    from decimalai.anthropic import agent_config

    support = agent_config("support")
    with support.run(variables=VALUES, skills=["order-support"]) as run:
        assert run.system[-1]["text"].endswith(BODIES["order-support"])


@pytest.mark.asyncio
async def test_an_async_anthropic_run_fetches_named_skills_off_the_loop(claude_platform):
    from decimalai.anthropic import agent_config

    support = agent_config("support")
    async with support.run(DOCUMENT, variables=VALUES, skills=["damaged-item"]) as run:
        assert run.system[-1]["text"].endswith(BODIES["damaged-item"])
        assert run.tools == []
    assert claude_platform.routing_calls() == []


def test_an_anthropic_run_raises_for_a_skill_decimalai_has_none_by(claude_platform):
    from decimalai.anthropic import agent_config

    support = agent_config("support")
    with pytest.raises(ValueError, match="'read-10-k'"):
        with support.run(DOCUMENT, variables=VALUES, skills=["read-10-k"]):
            pass
