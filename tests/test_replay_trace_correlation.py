"""Lock in: replay links the trace IT produced, not a stale/concurrent one.

Deep-audit finding (sdk-data): replay.run() slept 200ms then took
``list_traces(limit=1)[0]`` and assumed it was the trace just produced.
Any concurrent trace for the same agent, or an async export slower than
the sleep, made it link the WRONG trace — silently corrupting eval scores.

The fix captures the most-recent trace id BEFORE running the agent and
accepts only a trace NEWER than that baseline.

No backend — the client is faked.

Since 2026-12-25 a replay goes by what its own process sent: "newer than the
baseline" is also true of a run the live agent recorded in the same second.
"""

from unittest.mock import MagicMock, patch

import decimalai.replay.tasks as tasks
from decimalai.replay.tasks import (
    ReplayPrompt,
    _latest_trace_id,
    _wait_for_new_trace,
)


class _FakeClient:
    """Returns whatever trace ids the test stages via ``next_ids``."""

    def __init__(self, id_sequence):
        # id_sequence: list of trace ids returned on successive list_traces
        self._seq = list(id_sequence)
        self.calls = 0

    def list_traces(self, limit=1, agent_name=None, **kw):
        idx = min(self.calls, len(self._seq) - 1)
        self.calls += 1
        tid = self._seq[idx]
        traces = [{"id": tid}] if tid is not None else []
        return {"traces": traces}


def test_wait_for_new_trace_rejects_stale_baseline():
    """If the most-recent trace is still the baseline (export lagged),
    _wait_for_new_trace keeps polling and only returns a NEWER id.
    """
    # First two polls still see the old trace, then the new one lands.
    client = _FakeClient(["old", "old", "new"])
    result = _wait_for_new_trace(
        client, "agent", baseline_trace_id="old", attempts=5, interval_s=0.0
    )
    assert result == "new", "should wait past the stale baseline for the new trace"


def test_wait_for_new_trace_times_out_rather_than_mislinking():
    """If no newer trace ever appears, return None instead of linking the
    stale baseline trace (the bug was linking the wrong trace anyway).
    """
    client = _FakeClient(["old"])
    result = _wait_for_new_trace(
        client, "agent", baseline_trace_id="old", attempts=3, interval_s=0.0
    )
    assert result is None, "must NOT return the stale baseline trace id"


def test_wait_for_new_trace_accepts_when_no_baseline():
    """First-ever trace (no baseline) is accepted immediately."""
    client = _FakeClient(["t1"])
    result = _wait_for_new_trace(
        client, "agent", baseline_trace_id=None, attempts=3, interval_s=0.0
    )
    assert result == "t1"


def test_run_links_new_trace_not_concurrent_one():
    """End-to-end: a concurrent trace for the same agent is present as the
    baseline; replay must link the trace the agent_fn just produced, NOT
    the pre-existing concurrent one.
    """
    prompt = ReplayPrompt(
        trace_id="original-123",
        user_input="hello",
        agent_name="support-agent",
    )

    # Baseline poll (before agent_fn) sees a concurrent trace "concurrent".
    # After agent_fn, polls return the freshly-produced "replay-fresh".
    fake_client = _FakeClient(["concurrent", "replay-fresh"])

    captured_link = {}

    def fake_link(original_id, replayed_id):
        captured_link["original"] = original_id
        captured_link["replayed"] = replayed_id
        return {"eval_score": 1.0, "eval_verdict": "pass"}

    with patch.object(tasks, "get_prompts", return_value=[prompt]), \
         patch.object(tasks, "link", side_effect=fake_link), \
         patch("decimalai._config._get_client", return_value=fake_client), \
         patch("decimalai.replay.tasks._wait_for_new_trace") as mock_wait:
        # Force the helper to behave deterministically: it must be handed the
        # concurrent baseline and return the fresh trace.
        mock_wait.return_value = "replay-fresh"

        results = tasks.run(agent_fn=lambda x: "out", agent_name="support-agent")

        # The baseline captured before agent_fn must be the concurrent trace.
        _, kwargs = None, None
        call = mock_wait.call_args
        # baseline is positional arg #3 (client, agent_name, baseline)
        baseline_passed = call.args[2] if len(call.args) >= 3 else call.kwargs.get("baseline_trace_id")
        assert baseline_passed == "concurrent", (
            "the pre-agent baseline should be the concurrent trace id"
        )

    assert captured_link["replayed"] == "replay-fresh", (
        "replay must link the freshly-produced trace, not the concurrent one"
    )
    assert results.completed == 1


def test_wait_for_new_trace_sends_the_run_before_it_starts_looking(monkeypatch):
    """The run just made waits in this process's own queue: over a slow line, two seconds of looking ended before it was
    sent, and the replay was counted as one that recorded nothing."""
    import decimalai

    arrived = ["old"]
    monkeypatch.setattr(decimalai, "flush", lambda: arrived.append("new"))
    client = MagicMock()
    client.list_traces.side_effect = lambda **_: {"traces": [{"id": arrived[-1]}]}
    assert _wait_for_new_trace(client, "agent", baseline_trace_id="old", attempts=1, interval_s=0.0) == "new"


class _Live:
    """The platform while the live agent is busy: a run of its own arrives before every look."""

    def __init__(self):
        self.n = 0

    def list_traces(self, **_):
        self.n += 1
        return {"traces": [{"id": f"live-{self.n}"}]}


def _replayed(agent_fn, monkeypatch, prompts=("a", "b")):
    from decimalai import _config

    monkeypatch.setattr(_config, "delivered_runs", {}, raising=False)
    links = []
    asked = [ReplayPrompt(trace_id=f"old-{q}", user_input=q, agent_name="bot") for q in prompts]
    with patch.object(tasks, "get_prompts", return_value=asked), \
         patch.object(tasks, "link", side_effect=lambda a, b: links.append((a, b)) or {"eval_verdict": "pass"}), \
         patch("decimalai._config._get_client", return_value=_Live()):
        return links, tasks.run(agent_fn=agent_fn, agent_name="bot")


def _sends(run_id, agent_name="bot"):
    from decimalai import _config

    _config.delivered_runs[agent_name] = run_id


def test_a_replay_is_linked_to_the_run_it_made_not_to_a_customer_s(monkeypatch):
    links, _ = _replayed(lambda q: _sends(f"new-{q}"), monkeypatch)
    assert links == [("old-a", "new-a"), ("old-b", "new-b")]


def test_a_replay_that_sent_nothing_does_not_take_a_customer_s_run(monkeypatch):
    links, results = _replayed(lambda q: _sends("new-a") if q == "a" else None, monkeypatch)
    assert links == [("old-a", "new-a")]
    assert (results.completed, results.passed, results.failed) == (2, 1, 1)


def test_an_agent_that_runs_somewhere_else_is_found_on_the_platform(monkeypatch):
    """Its runs never pass through this process, so the first newer one is all there is to go by."""
    links, _ = _replayed(lambda q: _sends("helper-run", "another-bot"), monkeypatch, prompts=("a",))
    assert links == [("old-a", "live-2")]


def test_the_client_remembers_the_runs_it_delivered(monkeypatch):
    from decimalai import _config
    from decimalai._client import DecimalAIClient
    from decimalai.schema.trace import RunTrace

    monkeypatch.setattr(_config, "delivered_runs", {})
    client = DecimalAIClient(api_key="dai_sk_test", base_url="http://localhost:1")
    monkeypatch.setattr(client, "_request_with_retry", lambda *a, **k: MagicMock())
    run = RunTrace(agent_name="bot", manifest_id="v1")
    client.ingest_trace(run)
    assert _config.delivered_runs == {"bot": str(run.id)}
