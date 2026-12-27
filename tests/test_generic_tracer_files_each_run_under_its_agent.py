"""A run traced by hand is filed under a version of its own agent, and an unchanged agent keeps one.

The generic tracer (``start_trace`` / ``@trace``) kept one version id for the whole process. With
two agents in one program, the documented multi-agent setup, every run after the first round went
under whichever agent had registered last: the parent's runs under the child's version, the child's
under the parent's. Two agents made of the same parts were worse off still: the second one looked
like a repeat, never got a version, and all its runs went under the first one's.

An agent's own runs had the same trouble. Tools are only seen when a run calls them, so an agent
got another version each time a run called something else.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any, Dict, List

import pytest

import decimalai
import decimalai._config as cfg
import decimalai.decorators as decorators
import decimalai.generic as generic
from decimalai.schema.manifest import MOST_TOOLS, ManifestTracker


class _Platform:
    """Keeps every version and every run it is sent, as the platform does."""

    def __init__(self) -> None:
        self.versions: Dict[str, Any] = {}
        self.registrations: Counter = Counter()
        self.runs: List[Any] = []
        self.refuses: Dict[str, int] = {}
        self._lock = threading.Lock()

    def register_manifest(self, snapshot: Any) -> Dict[str, Any]:
        with self._lock:
            self.registrations[snapshot.agent_name] += 1
            if self.refuses.get(snapshot.agent_name, 0) > 0:
                self.refuses[snapshot.agent_name] -= 1
                raise RuntimeError(f"no room for {snapshot.agent_name}")
            version = f"{snapshot.agent_name}@{snapshot.manifest_hash[:12]}"
            self.versions[version] = snapshot
            return {"manifest_id": version, "status": "ok"}

    def ingest_trace(self, trace: Any) -> Dict[str, Any]:
        with self._lock:
            self.runs.append(trace)
        return {"id": str(trace.id)}

    # ── what the tests ask ──

    def versions_of(self, agent: str) -> List[str]:
        """The versions this agent's runs are filed under, in the order the runs came."""
        cfg._sender.flush(timeout=30.0)
        return [run.manifest_id for run in self.runs if run.agent_name == agent]

    def parts(self, version: str) -> Dict[str, set]:
        found: Dict[str, set] = {}
        for part in self.versions[version].components:
            found.setdefault(part.component_type, set()).add(part.component_name)
        return found

    def misfiled(self) -> List[str]:
        """Runs that are filed under no stored version, or under another agent's."""
        cfg._sender.flush(timeout=30.0)
        return [f"{run.agent_name} -> {run.manifest_id}" for run in self.runs
                if run.manifest_id not in self.versions
                or self.versions[run.manifest_id].agent_name != run.agent_name]


@pytest.fixture
def platform(monkeypatch, tmp_path) -> _Platform:
    monkeypatch.chdir(tmp_path)  # no skill folders to discover
    monkeypatch.setattr(decorators, "_registered_tools", {})  # none left over from another test
    monkeypatch.setattr(cfg, "_config", cfg.DecimalConfig(
        api_key="dai_sk_test", base_url="http://platform.test", enabled=True))
    fake = _Platform()
    monkeypatch.setattr(cfg, "_client", fake)
    monkeypatch.setattr("decimalai._config._MANIFEST_RETRY_BACKOFFS_S", (0.0, 0.0, 0.0))
    monkeypatch.setattr(generic, "_manifest_tracker", ManifestTracker())  # it has registered nothing yet
    return fake


def _run(agent: str, *tools: str, models=("gpt-4o",), **about) -> None:
    with decimalai.start_trace(agent_name=agent, **about) as run:
        for model in models:
            run.log_llm_call(model=model, input=[{"role": "user", "content": "hi"}], output={"content": "ok"})
        for tool in tools:
            run.log_tool_call(name=tool, input="x", output="y")


# ── several agents in one program ─────────────────────────────────────────────


def test_a_parent_and_its_child_keep_their_own_versions(platform):
    """The multi-agent guide's example, for three trips instead of one."""
    for _ in range(3):
        with decimalai.start_trace(agent_name="travel-planner", subagents=[{"name": "flight_agent"}]) as parent:
            with decimalai.start_trace(agent_name="flight_agent", parent_trace_id=parent.get_trace_id()) as child:
                child.log_llm_call(model="gpt-4o", input=[{"role": "user", "content": "SFO to NRT"}],
                                   output={"content": "Found 3 flights."})

    assert platform.misfiled() == []
    assert len(set(platform.versions_of("travel-planner"))) == 1
    assert len(set(platform.versions_of("flight_agent"))) == 1
    assert platform.registrations == {"travel-planner": 1, "flight_agent": 1}


def test_two_agents_made_of_the_same_parts_each_have_a_version(platform):
    for _ in range(2):
        _run("writer")
        _run("reviewer")

    assert platform.misfiled() == []
    assert platform.registrations == {"writer": 1, "reviewer": 1}


def test_agents_that_finish_at_the_same_moment_are_not_mixed_up(platform):
    agents = [f"agent-{n}" for n in range(8)]
    together = threading.Barrier(len(agents))

    def work(agent: str) -> None:
        for n in range(10):
            together.wait(timeout=30)
            _run(agent, "search" if n % 2 else "refund")

    threads = [threading.Thread(target=work, args=(agent,)) for agent in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert platform.misfiled() == []
    assert len(platform.runs) == 80


def test_a_trace_built_by_hand_does_not_carry_another_agents_version(platform):
    _run("writer")
    with decimalai.start_trace(agent_name="reviewer", auto_send=False) as run:
        pass
    assert run.build_trace().manifest_id is None

    with decimalai.start_trace(agent_name="writer", auto_send=False) as run:
        pass
    assert run.build_trace().manifest_id == platform.versions_of("writer")[0]


def test_one_agents_refused_version_does_not_hold_up_the_other(platform):
    platform.refuses["reviewer"] = 4  # the three attempts at the end of its run, and one more
    _run("reviewer")
    _run("writer")
    _run("reviewer")

    assert platform.misfiled() == []
    assert len(platform.versions_of("reviewer")) == 2
    assert len(platform.versions_of("writer")) == 1


def test_a_run_held_for_its_version_gets_that_version_and_not_a_later_one(platform):
    """The platform takes the version only after the agent has moved on to another."""
    platform.refuses["reviewer"] = 3
    _run("reviewer", models=("gpt-4o",))
    _run("reviewer", models=("gpt-4.1",))

    first, second = sorted(platform.versions_of("reviewer"), key=lambda v: sorted(platform.parts(v)["model"]))
    assert platform.parts(first)["model"] == {"gpt-4.1"}
    assert platform.parts(second)["model"] == {"gpt-4o"}


# ── one agent whose runs show different parts of it ───────────────────────────


def test_an_unchanged_agent_keeps_one_version_whatever_its_runs_call(platform):
    _run("support", "look_up", "refund")
    for tools in ((), ("look_up",), ("refund",), (), ("refund", "look_up")):
        _run("support", *tools)

    assert platform.misfiled() == []
    assert len(set(platform.versions_of("support"))) == 1
    assert platform.registrations["support"] == 1


def test_a_tool_seen_for_the_first_time_joins_the_ones_seen_before(platform):
    _run("support", "look_up")
    _run("support", "refund")
    _run("support", "look_up")

    look_up, both, again = platform.versions_of("support")
    assert platform.parts(look_up)["tool"] == {"look_up"}
    assert platform.parts(both)["tool"] == {"look_up", "refund"}
    assert again == both


def test_one_agents_tools_are_not_the_others(platform):
    _run("support", "refund")
    _run("research", "search")

    [support], [research] = platform.versions_of("support"), platform.versions_of("research")
    assert platform.parts(support)["tool"] == {"refund"}
    assert platform.parts(research)["tool"] == {"search"}


def test_two_models_tried_side_by_side_stay_two_versions(platform):
    for _ in range(3):
        _run("support", models=("gpt-4o",))
        _run("support", models=("gpt-4.1",))

    filed = platform.versions_of("support")
    assert [platform.parts(version)["model"] for version in filed] == [{"gpt-4o"}, {"gpt-4.1"}] * 3
    assert platform.registrations["support"] == 2, "a shape the platform already has was sent again"


def test_a_run_that_needs_a_second_model_now_and_then_is_the_same_agent(platform):
    _run("support", models=("gpt-4o", "gpt-4o-mini"))
    for models in (("gpt-4o",), (), ("gpt-4o-mini",), ("gpt-4o", "gpt-4o-mini")):
        _run("support", models=models)

    assert len(set(platform.versions_of("support"))) == 1
    assert platform.registrations["support"] == 1


def test_another_setting_for_the_same_model_is_another_version(platform):
    for temperature in (0.0, 0.7, 0.0):
        with decimalai.start_trace(agent_name="support") as run:
            run.log_llm_call(model="gpt-4o", input=[], output={"content": "ok"}, temperature=temperature)

    cold, warm, again = platform.versions_of("support")
    assert cold != warm
    assert again == cold


def test_an_agent_name_per_customer_does_not_fill_the_memory(platform, monkeypatch):
    monkeypatch.setattr("decimalai.schema.manifest.MOST_AGENTS", 2)
    for customer in ("ann", "bob", "ann", "cem", "ann", "bob"):
        _run(customer, "look_up")

    assert platform.misfiled() == []
    assert list(generic._agents) == ["ann", "bob"]  # the two seen last
    assert platform.registrations == {"ann": 1, "bob": 2, "cem": 1}  # one that was forgotten starts afresh
    assert len(set(platform.versions_of("bob"))) == 1


def test_tool_names_made_up_for_each_run_do_not_make_an_endless_version(platform):
    """``fetch_4711`` and the like: every new name is a new version, and each would hold all the names before."""
    for n in range(MOST_TOOLS + 40):
        _run("fetcher", f"fetch_{n}")

    last = platform.versions_of("fetcher")[-1]
    assert len(platform.parts(last)["tool"]) == MOST_TOOLS
    assert platform.registrations["fetcher"] == MOST_TOOLS
