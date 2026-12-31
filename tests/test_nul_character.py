"""A NUL character in a run's text must not lose the run.

``"\\x00"`` is a valid character in Python and in JSON, and Postgres can't store it: the platform
refused the whole run (HTTP 400), or left it out of a batch it otherwise stored. A tool that reads a
binary file or decodes UTF-16 as UTF-8 returns one. It is taken out of what is sent, wherever it is.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from decimalai._client import DecimalAIClient
from decimalai.schema.manifest import ComponentSnapshot, ManifestSnapshot
from decimalai.schema.trace import LlmCallRecord, RunTrace, ToolCallRecord, TraceSpan

NOW = datetime(2026, 12, 31, tzinfo=timezone.utc)
BAD, GOOD = "order\x00 4312", "order 4312"


@pytest.fixture
def sent():
    """The client, with ``.bodies``: each request body as it left, decoded."""
    client = DecimalAIClient(api_key="dai_sk_test", base_url="http://platform.test")
    client.bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        client.bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "ok", "manifest_id": "man_1", "count": 1})

    client._http = httpx.Client(base_url="http://platform.test", transport=httpx.MockTransport(answer))
    return client


def _run(text: str) -> RunTrace:
    """A run with ``text`` in every place an agent, a tool or a user can put one."""
    return RunTrace(
        agent_name="support", started_at=NOW, ended_at=NOW, session_id="chat-1",
        user_input_preview=text, final_output=text, error_message=text,
        llm_calls=[LlmCallRecord(
            model_name="m", rendered_input=[{"role": "user", "content": text}], output={"content": text},
            tool_calls=[ToolCallRecord(tool_name="lookup", args={text: [text, {"deep": text}]}, result=text)])],
        spans=[TraceSpan(name="lookup", started_at=NOW, ended_at=NOW, input_preview=text, output_preview=text,
                         attributes={"note": text})])


SENDS = {
    "a run": lambda client, run: client.ingest_trace(run),
    "a batch": lambda client, run: client.ingest_traces_batch([run]),
    "a raw run": lambda client, run: client.ingest_raw_trace(run.model_dump(mode="json")),
    "raw runs": lambda client, run: client.ingest_raw_traces_batch([run.model_dump(mode="json")]),
}


@pytest.mark.parametrize("send", SENDS.values(), ids=SENDS)
def test_a_run_is_sent_without_its_nul_characters_and_with_the_rest_of_its_text(sent, send):
    run = _run(BAD)
    send(sent, run)
    [body] = sent.bodies
    body = body[0] if isinstance(body, list) else body
    assert "\\u0000" not in json.dumps(body)
    [call] = body["llm_calls"]
    assert (body["user_input_preview"], body["final_output"], body["error_message"]) == (GOOD, GOOD, GOOD)
    assert call["rendered_input"] == [{"role": "user", "content": GOOD}]
    assert call["tool_calls"][0]["args"] == {GOOD: [GOOD, {"deep": GOOD}]}
    assert call["tool_calls"][0]["result"] == GOOD
    assert body["spans"][0]["attributes"]["note"] == GOOD
    assert run.final_output == BAD, "the program's own copy is left alone"


def test_a_score_is_sent_without_the_nul_characters_of_its_reason(sent):
    sent.push_eval_scores("run-1", "mine", [{"name": "right", "score": 0.0, "reason": BAD}], metadata={"answer": BAD})
    [body] = sent.bodies
    assert body["scores"] == [{"name": "right", "score": 0.0, "reason": GOOD}]
    assert body["metadata"] == {"answer": GOOD}


def test_a_version_is_sent_without_the_nul_characters_of_its_prompt(sent):
    sent.register_manifest(ManifestSnapshot(agent_name="support", manifest_hash="h", components=[
        ComponentSnapshot(component_type="prompt", component_name="system", content_hash="c",
                          schema_json={"content": BAD})]))
    [body] = sent.bodies
    assert body["components"][0]["schema_json"] == {"content": GOOD}


def test_text_that_only_spells_out_a_nul_is_sent_as_it_is(sent):
    """Six ordinary characters, as in a tool's arguments kept as JSON text."""
    spelled = json.dumps({"text": BAD})
    sent.ingest_trace(_run(spelled))
    assert sent.bodies[0]["final_output"] == spelled
