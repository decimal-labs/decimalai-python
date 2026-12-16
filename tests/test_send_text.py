"""``init(send_text=False)``: nothing a person or a model wrote leaves the process.

An app whose prompts carry private documents can still send DecimalAI each run's record
(timings, tokens, models, tools, scores, prompt and skill versions) if no text rides along.
These check the bytes on the wire for every way text could leave: the four trace ingest
methods (the only senders of a trace, which ``test_client_trace_identity`` guards), manifest
registration, and the ranking request a run makes with its message.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List
from unittest.mock import MagicMock

import httpx
import pytest

import decimalai
import decimalai._agent_binding as binding
import decimalai._config as cfg
from decimalai._client import DecimalAIClient
from decimalai._config import DecimalConfig, _sends_text
from decimalai._text_free import manifest_without_text, trace_without_text
from decimalai.schema.common import SpanType
from decimalai.schema.manifest import _hash_content, extract_from_config
from decimalai.schema.trace import LlmCallRecord, RunTrace, ToolCallRecord, TraceSpan
from decimalai.skill_router import SkillRouter
from tests.test_agent_binding import Binding, prompt
from tests.test_named_skills import PrivatePlatform

DOC_TEXT = "ACME-PRIVATE-FILING-TEXT"
BASE = "http://send-text.test"


def _trace() -> RunTrace:
    """A trace with the document text in every field that can hold text."""
    return RunTrace(
        agent_name="filing-reader",
        user_input_preview=DOC_TEXT, final_output_preview=DOC_TEXT, final_output=DOC_TEXT,
        error_code="E_TIMEOUT", error_message=f"timed out reading {DOC_TEXT}",
        spans=[TraceSpan(span_type=SpanType.LLM, name="llm:claude-haiku-5-5",
                         input_preview=DOC_TEXT, output_preview=DOC_TEXT,
                         attributes={"decimal.prompt.version": 4, "decimal.agent": "filing-reader",
                                     "input.value": DOC_TEXT})],
        llm_calls=[LlmCallRecord(
            provider="anthropic", model_name="claude-haiku-5-5", input_tokens=1200, output_tokens=80,
            rendered_input=[{"role": "user", "content": DOC_TEXT}],
            output={"role": "assistant", "content": DOC_TEXT},
            tool_calls=[ToolCallRecord(tool_name="read_section", args={"query": DOC_TEXT}, result=DOC_TEXT)],
        )],
        eval_scores=[{"name": "quotes_found", "score": 1.0, "passed": True, "reason": f"found {DOC_TEXT}",
                      "category": "quality", "source": "custom", "metadata": {"quote": DOC_TEXT}}],
        skills_delivered=["read-10-k"],
        skills_delivered_versions=[{"name": "read-10-k", "hash": "a" * 64}],
        session_metadata={"framework": "anthropic"},
    )


class _Wire:
    """A client whose transport records every request instead of sending it."""

    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []
        self.client = DecimalAIClient(api_key="dai_sk_test", base_url=BASE)
        self.client._http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/api/v1/traces/batch":
            return httpx.Response(200, json={"count": len(json.loads(request.content))})
        if request.url.path == "/api/v1/manifests":
            return httpx.Response(200, json={"manifest_id": "m", "status": "created"})
        return httpx.Response(200, json={"id": "t", "spans": 0, "llm_calls": 0})

    def bodies(self, path: str) -> List[Any]:
        return [json.loads(r.content) for r in self.requests if r.url.path == path]

    def everything(self) -> str:
        return " ".join(r.content.decode("utf-8", "replace") for r in self.requests)


@pytest.fixture
def wire() -> _Wire:
    return _Wire()


@pytest.fixture
def text_off(monkeypatch):
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url=BASE, send_text=False))


def _sent(wire: _Wire, how: str) -> List[Any]:
    trace = _trace()
    if how == "ingest_trace":
        wire.client.ingest_trace(trace)
        return wire.bodies("/api/v1/traces")
    if how == "ingest_traces_batch":
        wire.client.ingest_traces_batch([trace])
        return wire.bodies("/api/v1/traces/batch")[0]
    payload = json.loads(trace.model_dump_json())
    if how == "ingest_raw_trace":
        wire.client.ingest_raw_trace(payload)
        return wire.bodies("/api/v1/traces")
    wire.client.ingest_raw_traces_batch([payload])
    return wire.bodies("/api/v1/traces/batch")[0]


HOW = ["ingest_trace", "ingest_traces_batch", "ingest_raw_trace", "ingest_raw_traces_batch"]


@pytest.mark.parametrize("how", HOW)
def test_a_trace_sent_with_send_text_off_carries_no_text(wire, text_off, how):
    [body] = _sent(wire, how)
    assert DOC_TEXT not in wire.everything()
    assert body["agent_name"] == "filing-reader" and body["error_code"] == "E_TIMEOUT"
    call = body["llm_calls"][0]
    assert (call["model_name"], call["input_tokens"], call["output_tokens"]) == ("claude-haiku-5-5", 1200, 80)
    assert call["tool_calls"][0]["tool_name"] == "read_section"
    assert body["spans"][0]["attributes"] == {"decimal.prompt.version": 4, "decimal.agent": "filing-reader"}
    assert body["eval_scores"] == [{"name": "quotes_found", "score": 1.0, "passed": True,
                                    "category": "quality", "source": "custom"}]
    assert body["skills_delivered_versions"] == [{"name": "read-10-k", "hash": "a" * 64}]
    assert body["session_metadata"] == {"framework": "anthropic"}


@pytest.mark.parametrize("how", HOW)
def test_text_is_sent_by_default(wire, monkeypatch, how):
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url=BASE))
    _sent(wire, how)
    assert DOC_TEXT in wire.everything(), "the default is unchanged"


def test_the_trace_in_the_process_keeps_its_text(wire, text_off):
    trace = _trace()
    wire.client.ingest_trace(trace)
    assert trace.final_output == DOC_TEXT and trace.llm_calls[0].rendered_input[0]["content"] == DOC_TEXT


def test_a_manifest_keeps_each_prompts_hash_and_loses_its_text(wire, text_off):
    manifest = extract_from_config("filing-reader", prompts={"system": f"Read {DOC_TEXT} carefully."},
                                   models={"main": {"model": "claude-haiku-5-5"}})
    wire.client.register_manifest(manifest)
    [body] = wire.bodies("/api/v1/manifests")
    assert DOC_TEXT not in wire.everything()
    [prompt_component] = [c for c in body["components"] if c["component_type"] == "prompt"]
    assert prompt_component["content_hash"] == _hash_content(f"Read {DOC_TEXT} carefully.")
    assert body["manifest_hash"] == manifest.manifest_hash, "the manifest is the same manifest"


def test_stripping_never_edits_what_it_is_given():
    payload = json.loads(_trace().model_dump_json())
    before = json.dumps(payload, sort_keys=True)
    assert DOC_TEXT not in json.dumps(trace_without_text(payload))
    manifest = json.loads(extract_from_config("a", prompts={"system": DOC_TEXT}).model_dump_json())
    assert DOC_TEXT not in json.dumps(manifest_without_text(manifest))
    assert json.dumps(payload, sort_keys=True) == before


# ── ranking ──────────────────────────────────────────────────


@pytest.fixture
def ranking(monkeypatch):
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url=BASE, send_text=False))
    monkeypatch.setattr(cfg, "_client", MagicMock())
    monkeypatch.setattr(binding, "_in_background", lambda fn, *args: fn(*args))
    fake = PrivatePlatform()
    router = SkillRouter(api_key="dai_sk_test", base_url=BASE, inject_body=False)
    monkeypatch.setattr(router, "_request", fake.request)
    fake.router = router
    return fake


def test_a_run_is_ranked_without_its_message(ranking):
    support = Binding(prompt(), ranking.router)
    first = support.run(f"Summarize: {DOC_TEXT}")
    support.run(f"And now: {DOC_TEXT}")
    assert not ranking.anything_carries(DOC_TEXT)
    assert [s[1] for s in ranking.routing_calls()] == ["/api/v1/skills/menu"] * 2
    assert "| damaged-item |" in first and "| order-support |" in first, "the agent's whole list"


def test_with_load_skill_off_a_run_gets_no_list_it_could_not_open(ranking, monkeypatch, caplog):
    monkeypatch.setattr(cfg._config, "load_skill_tool", False)
    support = Binding(prompt(), ranking.router)
    with caplog.at_level(logging.WARNING):
        text = support.run(f"Summarize: {DOC_TEXT}")
    assert text == "You help customers with orders."
    assert "run(skills=[...])" in caplog.text
    assert not ranking.anything_carries(DOC_TEXT)


def test_named_skills_still_reach_a_run_with_load_skill_off(ranking, monkeypatch):
    import decimalai._agent as agent_mod
    from decimalai._agent import SavedPrompt

    monkeypatch.setattr(cfg._config, "load_skill_tool", False)
    monkeypatch.setattr(agent_mod, "_skill_router_singleton", ranking.router)
    monkeypatch.setattr(agent_mod, "read_prompt", lambda name, **kwargs: SavedPrompt(
        agent_name="support", system_prompt="Read it.", version_number=1, content_hash="c" * 64))
    run = decimalai.agent_config("support").run(DOC_TEXT, skills=["damaged-item"])
    assert run.system.startswith("Read it.\n\n## Skill: damaged-item")
    assert not ranking.anything_carries(DOC_TEXT)


# ── the setting ──────────────────────────────────────────────


def test_init_takes_send_text(monkeypatch):
    decimalai.init(api_key="dai_sk_test", base_url=BASE, verify=False, send_text=False)
    assert cfg._config.send_text is False and _sends_text() is False
    decimalai.init(api_key="dai_sk_test", base_url=BASE, verify=False)
    assert _sends_text() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_the_environment_turns_it_off_before_and_after_init(monkeypatch, value):
    monkeypatch.setenv("DECIMALAI_SEND_TEXT", value)
    monkeypatch.setattr(cfg, "_config", None)
    assert _sends_text() is False
    assert DecimalConfig(api_key="dai_sk_test").send_text is False
