"""A version registered with ``register_manifest()`` is the one the agent's runs go under.

The docs call it a contract: a run that uses a tool or a model it doesn't list is flagged. No run ever was.
The first run registered a version of its own, made of what it had shown, and took the place of the one
written down by hand. With it went what only a person can say, such as the sub-agents of a framework that
doesn't show them.

What was declared counts as declared. The rest is what the runs show.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import httpx
import pytest

import decimalai
import decimalai._config as cfg
from decimalai._client import DecimalAPIError

import tests.test_a_run_goes_under_the_version_it_ran as harness

TOOL = {"name": "look_up_order", "schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}}
AGENT: Dict[str, Any] = {
    "tools": [TOOL],
    "prompts": {"system": "You help."},
    "models": {"default": {"provider": "openai", "model": "model-one"}},
}


class Platform(harness.Platform):
    def __init__(self) -> None:
        super().__init__()
        self.asked: List[Any] = []  # every version it was asked to store, as sent
        self.refusal: Any = None

    def register_manifest(self, snapshot: Any) -> Dict[str, Any]:
        self.asked.append(snapshot)
        if self.refusal is not None:
            raise self.refusal
        version = f"{snapshot.agent_name}@{snapshot.manifest_hash[:12]}"
        self._stored.add(version)
        return {"manifest_id": version, "status": "ok"}

    def filed(self) -> List[str]:
        """The versions the runs are filed under, in the order they came."""
        self.send()
        assert self.turned_away == self.lost == []
        return [version for _, version in self.runs]

    def last_version(self) -> Any:
        """The version the latest run is filed under, as the run itself registered it."""
        wanted = self.filed()[-1]
        return next(sent for sent in reversed(self.asked) if f"{sent.agent_name}@{sent.manifest_hash[:12]}" == wanted)


def parts(version: Any) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {}
    for part in version.components:
        found.setdefault(part.component_type, []).append(part.component_name)
    return {kind: sorted(names) for kind, names in found.items()}


@pytest.fixture
def platform(monkeypatch, tmp_path) -> Platform:
    return harness.connected(Platform(), monkeypatch, tmp_path)


def _opentelemetry(monkeypatch: Any) -> Callable[[str], None]:
    pytest.importorskip("opentelemetry.sdk.trace")
    from decimalai.otel import DecimalSpanExporter
    from tests.test_a_version_holds_the_tools_offered import ROOT, _Span

    exporter = DecimalSpanExporter(agent_name="support")
    return lambda model: exporter._finalize_trace(1, [
        ROOT, _Span("chat", 2, 1, gen_ai__operation__name="chat", gen_ai__request__model=model)])


FRAMEWORKS = {**harness.FRAMEWORKS, "OpenTelemetry": _opentelemetry}


@pytest.fixture(params=FRAMEWORKS)
def run(request, monkeypatch, platform) -> Callable[[str], None]:
    return FRAMEWORKS[request.param](monkeypatch)


def test_the_agents_runs_go_under_it(platform, run):
    version = decimalai.register_manifest("support", **AGENT)["manifest_id"]
    run("model-one")
    run("model-two")  # not the declared one: flagged, not a version of its own
    assert platform.filed() == [version, version]
    assert all(sent.is_closed_world for sent in platform.asked)


def test_what_nobody_declared_is_what_the_runs_show(platform, run):
    decimalai.register_manifest("support", subagents=[{"name": "flights"}, {"name": "hotels"}])
    run("model-one")
    version = platform.last_version()
    assert parts(version)["subagent"] == ["flights", "hotels"]
    (model,) = [part.schema_json for part in version.components if part.component_type == "model"]
    assert "model-one" in model.values()
    assert version.is_closed_world


def test_nobody_is_held_to_what_nobody_wrote_down(platform, run):
    """Say an agent's sub-agents are declared and nothing else. Its model stands in the version because its runs
    show it. A run with another model breaks no promise."""
    decimalai.register_manifest("support", subagents=[{"name": "flights"}], tools=[TOOL])
    run("model-one")
    observed = platform.last_version().component_summary_json["observed"]
    assert "model" in observed and not {"tool", "subagent"} & set(observed)


def test_a_whole_contract_says_nothing_of_the_runs(platform, run):
    decimalai.register_manifest("support", **AGENT)
    run("model-one")
    assert "observed" not in platform.last_version().component_summary_json


def test_the_latest_declaration_counts(platform, run):
    other = {**AGENT, "tools": [TOOL, {"name": "refund_order"}]}
    declared = []
    for agent in (AGENT, other, AGENT):
        declared.append(decimalai.register_manifest("support", **agent)["manifest_id"])
        run("model-one")
    assert platform.filed() == declared
    assert declared[0] == declared[2] != declared[1]


def test_other_agents_are_not_concerned(platform, run):
    decimalai.register_manifest("billing", **AGENT)
    run("model-one")
    version = platform.last_version()
    assert version.agent_name == "support" and "tool" not in parts(version)
    assert not version.is_closed_world


def test_a_description_is_no_contract(platform, run):
    version = decimalai.register_manifest("support", contract_mode="descriptive", **AGENT)["manifest_id"]
    (by_hand,) = platform.asked
    assert by_hand.contract_mode == "descriptive" and not by_hand.is_closed_world
    run("model-one")
    assert platform.filed() == [version]
    # Only the person who wrote it says that it is no contract. A run says what it ran.
    assert all(sent.contract_mode is None and not sent.is_closed_world for sent in platform.asked[1:])


def test_a_declaration_the_platform_will_never_store_does_not_cost_the_runs(platform, run):
    platform.refusal = DecimalAPIError(httpx.Response(
        422, json={"detail": "no"}, request=httpx.Request("POST", "http://platform.test/api/v1/manifests")))
    with pytest.raises(DecimalAPIError):
        decimalai.register_manifest("support", **AGENT)
    platform.refusal = None
    run("model-one")
    assert "tool" not in parts(platform.last_version())


def test_a_declaration_made_while_the_platform_is_away_holds(platform, run):
    platform.refusal = RuntimeError("no available instance")
    with pytest.raises(RuntimeError):
        decimalai.register_manifest("support", **AGENT)
    platform.refusal = None
    run("model-one")
    version = platform.last_version()
    assert parts(version) == {"tool": ["look_up_order"], "prompt": ["system"], "model": ["default"]}
    assert version.is_closed_world


def test_the_contract_travels_without_text(platform, monkeypatch):
    from decimalai._client import _outgoing_manifest

    monkeypatch.setattr(cfg._config, "send_text", False)
    decimalai.register_manifest("support", contract_mode="descriptive", tools=[TOOL])
    assert _outgoing_manifest(platform.asked[-1].model_dump(mode="json"))["contract_mode"] == "descriptive"
    decimalai.register_manifest("support", tools=[TOOL])
    harness.FRAMEWORKS["start_trace"](monkeypatch)("model-one")
    sent = _outgoing_manifest(platform.asked[-1].model_dump(mode="json"))
    assert sent["is_closed_world"] is True and sent["component_summary_json"]["observed"] == ["model"]


# ── the check on a pull request ────────────────────────────────────────────────────────────────────


def test_the_check_on_a_pull_request_describes_the_agent_as_its_runs_do(platform, tmp_path):
    """The app declares its agent when it is imported, in CI as in production."""
    in_production = decimalai.register_manifest("support", **AGENT)["manifest_id"]
    in_ci = decimalai.flush_manifest_for_ci("support", output_path=str(tmp_path / "id.txt"))["manifest_id"]
    assert in_ci == in_production


def test_the_check_on_a_pull_request_makes_no_contract(platform, tmp_path):
    """A version is one and the same wherever it was made: production's runs would be held to it."""
    decimalai.flush_manifest_for_ci("support", output_path=str(tmp_path / "id.txt"), **AGENT)
    (in_ci,) = platform.asked
    assert not in_ci.is_closed_world and in_ci.contract_mode is None


def test_what_the_ci_step_is_told_comes_before_what_the_app_declared(platform, tmp_path):
    decimalai.register_manifest("support", **AGENT)
    decimalai.flush_manifest_for_ci("support", tools=[{"name": "refund_order"}], output_path=str(tmp_path / "id.txt"))
    assert parts(platform.asked[-1]) == {"tool": ["refund_order"], "prompt": ["system"], "model": ["default"]}
