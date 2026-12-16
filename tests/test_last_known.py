"""``support.snapshot()`` and ``agent_config(..., last_known=saved)``: run on the last version
DecimalAI served when DecimalAI can't be read.

A reader that runs as a fresh process for every job (a Cloud Run job, a cron) has no copy of
its agent in memory, so an outage at the moment it starts left it on its ``fallback=`` text
with no skills, and a lost key stopped it outright in a connected project. With a copy the
app keeps, it runs on what DecimalAI served last, and goes back to DecimalAI once it answers.
A rejected key and a deleted agent are answers, not outages, so neither runs on the copy: a
rejected key still stops it, and a deleted agent is created again and runs on its ``fallback=``.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest

import decimalai
import decimalai._agent as agent_mod
import decimalai._agent_binding as binding
import decimalai._config as cfg
from decimalai import _keyless as keyless
from decimalai._client import AgentNotFoundError
from decimalai._config import DecimalConfig, DecimalConfigError
from decimalai._last_known import check
from decimalai.skill_router import LOAD_SKILL_PROMPT_HINT, SkillRouter
from tests.test_agent_binding import BODIES
from tests.test_named_skills import PrivatePlatform

BASE = "http://last-known.test"
PROMPT = {"agent_name": "support", "system_prompt": "Read the filing.", "version_number": 7,
          "content_hash": "d" * 64, "label": "v7"}


class Rejected(Exception):
    status_code = 401


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A keyed SDK in a project of its own (no git, so nothing is connected), DecimalAI's prompt
    read and router faked, background work inline. ``world.down()`` takes DecimalAI away."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url=BASE, enabled=True))
    client = MagicMock()
    client.get_agent_prompt.side_effect = lambda name, version=None: dict(PROMPT)
    monkeypatch.setattr(cfg, "_client", client)
    monkeypatch.setattr(binding, "_in_background", lambda fn, *args: fn(*args))
    agent_mod._reset_prompt_cache()
    fake = PrivatePlatform()
    router = SkillRouter(api_key="dai_sk_test", base_url=BASE, inject_body=False)
    monkeypatch.setattr(router, "_request", fake.request)
    monkeypatch.setattr(agent_mod, "_skill_router_singleton", router)
    fake.router, fake.client, fake.tmp = router, client, tmp_path

    def down():
        client.get_agent_prompt.side_effect = httpx.ConnectError("DecimalAI is unreachable")
        fake.down = True
        fake.bodies_down = True

    def up():
        client.get_agent_prompt.side_effect = lambda name, version=None: dict(PROMPT)
        fake.down = False
        fake.bodies_down = False

    fake.go_down, fake.come_back = down, up
    yield fake
    agent_mod._reset_prompt_cache()


def saved(world):
    support = decimalai.agent_config("support")
    snapshot = support.snapshot()
    agent_mod._reset_prompt_cache()  # the next config is another process
    return json.loads(json.dumps(snapshot))  # what the app stored and read back


def test_a_snapshot_holds_the_prompt_the_list_and_every_listed_skills_text(world):
    snapshot = saved(world)
    assert snapshot["agent"] == "support" and snapshot["taken_at"]
    assert snapshot["prompt"] == {"text": "Read the filing.", "version": 7, "content_hash": "d" * 64,
                                  "label": "v7"}
    assert snapshot["menu_skills"] == ["damaged-item", "order-support"]
    assert "| damaged-item |" in snapshot["menu"]
    assert {s["name"]: s["body"] for s in snapshot["skills"]} == BODIES
    assert all(s["hash"] and s["version_id"] for s in snapshot["skills"])


def test_a_snapshot_is_only_taken_from_decimalai_itself(world):
    support = decimalai.agent_config("support")
    world.go_down()
    with pytest.raises(RuntimeError, match="snapshot"):
        support.snapshot()


def test_a_process_that_starts_during_an_outage_runs_on_the_last_known_version(world):
    snapshot = saved(world)
    world.go_down()
    support = decimalai.agent_config("support", fallback="Be careful.", last_known=snapshot)
    assert (support.prompt, support.prompt_version) == ("Read the filing.", 7)
    assert support.prompt_source == "decimalai (last known)"

    run = support.run("Where is my order?")
    assert run.system.startswith("Read the filing.\n\n## Available Skills")
    assert run.system.endswith(LOAD_SKILL_PROMPT_HINT)
    assert run.load_skill("damaged-item") == f"## Skill: damaged-item\n\n{BODIES['damaged-item']}"

    named = support.run("ACME 10-K", skills=["order-support"])
    assert named.system == f"Read the filing.\n\n## Skill: order-support\n\n{BODIES['order-support']}"


def test_without_a_copy_an_outage_at_start_is_what_it_was(world):
    world.go_down()
    support = decimalai.agent_config("support", fallback="Be careful.")
    assert (support.prompt, support.prompt_source) == ("Be careful.", "fallback (unreachable)")
    assert support.run("Where is my order?").system == "Be careful."


def test_a_config_started_from_the_copy_goes_back_to_decimalai_once_it_answers(world):
    snapshot = saved(world)
    world.go_down()
    support = decimalai.agent_config("support", last_known=snapshot)
    world.come_back()
    support._refresh_prompt()
    assert support.prompt_source == "decimalai"
    before = len(world.routing_calls())
    support.run("Where is my order?")
    assert len(world.routing_calls()) > before, "routed by DecimalAI again"


def test_a_refresh_during_the_outage_keeps_the_copy(world):
    snapshot = saved(world)
    world.go_down()
    support = decimalai.agent_config("support", fallback="Be careful.", last_known=snapshot)
    support._refresh_prompt()
    assert (support.prompt, support.prompt_source) == ("Read the filing.", "decimalai (last known)")


def test_a_named_skill_decimalai_cannot_serve_mid_run_comes_from_the_copy(world):
    snapshot = saved(world)
    support = decimalai.agent_config("support", last_known=snapshot)
    world.bodies_down = True
    run = support.run("ACME 10-K", skills=["damaged-item"])
    assert run.system.endswith(BODIES["damaged-item"])
    assert support.prompt_source == "decimalai", "only the skill text came from the copy"


def test_a_rejected_key_still_stops_the_agent(world):
    snapshot = saved(world)
    world.client.get_agent_prompt.side_effect = Rejected("HTTP 401")
    with pytest.raises(Rejected):
        decimalai.agent_config("support", last_known=snapshot)


def test_an_agent_decimalai_no_longer_has_is_created_again_and_runs_on_its_fallback(world):
    snapshot = saved(world)
    deleted = {"support"}

    def read(name, version=None):
        if name in deleted:
            raise AgentNotFoundError(
                httpx.Response(404, json={"detail": "Agent not found"},
                               request=httpx.Request("GET", f"{BASE}/api/v1/agents/{name}/prompt")),
                agent_name=name)
        return {"agent_name": name, "system_prompt": None, "version_number": None, "content_hash": None}

    world.client.get_agent_prompt.side_effect = read
    world.client.create_agent.side_effect = lambda name, **fields: deleted.discard(name)
    support = decimalai.agent_config("support", fallback="Be careful.", last_known=snapshot)
    world.client.create_agent.assert_called_once_with("support")
    assert (support.prompt, support.prompt_source) == ("Be careful.", "fallback (none saved)")


def test_a_lost_key_in_a_connected_project_runs_on_the_copy_and_sends_nothing(world, monkeypatch):
    snapshot = saved(world)
    (world.tmp / ".git").mkdir()
    (world.tmp / ".decimal").mkdir()
    (world.tmp / ".decimal" / keyless.LINK_FILE).write_text('org_slug = "acme"\n', encoding="utf-8")
    for name in ("DECIMAL_API_KEY", "DECIMALAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cfg, "_config", None)
    monkeypatch.setattr(cfg, "_client", None)
    keyless._reset()

    with pytest.raises(DecimalConfigError):
        decimalai.agent_config("support")
    sent = len(world.sent)
    support = decimalai.agent_config("support", last_known=snapshot)
    assert support.prompt_source == "decimalai (last known)"
    run = support.run("ACME 10-K", skills=["damaged-item"])
    assert run.system.endswith(BODIES["damaged-item"])
    assert support.run("Where is my order?").load_skill("order-support").endswith(BODIES["order-support"])
    assert len(world.sent) == sent, "nothing was sent"
    assert cfg._config is None and cfg._client is None


def test_the_anthropic_config_runs_on_the_copy_too(world, monkeypatch):
    pytest.importorskip("anthropic")
    import decimalai.anthropic as da

    monkeypatch.setattr(da, "_tracing_turned_on", True)
    monkeypatch.setattr(da, "_skill_router_singleton", world.router)
    snapshot = saved(world)
    world.go_down()
    support = da.agent_config("support", last_known=snapshot)
    assert support.prompt_source == "decimalai (last known)"
    with support.run("ACME 10-K", skills=["damaged-item"]) as run:
        assert run.system[0]["text"] == "Read the filing."
        assert run.system[-1]["text"].endswith(BODIES["damaged-item"])
    assert callable(support.snapshot)


# ── the copy itself ──────────────────────────────────────────


def test_a_copy_is_checked_when_the_config_starts(world):
    snapshot = saved(world)
    with pytest.raises(ValueError, match="snapshot"):
        check({"agent": "support"}, "support")
    with pytest.raises(ValueError, match="not of 'billing'"):
        check(snapshot, "billing")
    damaged = dict(snapshot, skills=[{"name": "damaged-item"}])
    with pytest.raises(ValueError, match="damaged"):
        decimalai.agent_config("support", last_known=damaged)
    assert check(snapshot, "support") == snapshot and check(snapshot, "support") is not snapshot
