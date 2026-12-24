"""`decimalai replay run BATCH_ID` must iterate the batch's tasks and
submit a per-task result (so the batch advances), NOT replay the whole agent.
"""

from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from decimalai.cli.main import cli


def _batch():
    return {
        "id": "b1",
        "agent_name": "a",
        "tasks": [
            {"id": "rt1", "status": "pending",
             "task_input": {"user_input": "hi", "agent_name": "a"}},
            {"id": "rt2", "status": "completed",
             "task_input": {"user_input": "x", "agent_name": "a"}},
        ],
    }


def test_replay_run_is_batch_aware():
    client = MagicMock()
    client.get_replay_batch.return_value = _batch()
    client.submit_replay_result.return_value = {"eval_verdict": "keep"}

    with patch("decimalai._config._get_client", return_value=client), \
         patch("decimalai.replay.tasks.load_agent_fn", return_value=lambda x: "out"), \
         patch("decimalai.replay.tasks._latest_trace_id", return_value="base"), \
         patch("decimalai.replay.tasks._wait_for_new_trace", return_value="new-trace"), \
         patch("decimalai.init"):
        result = CliRunner().invoke(cli, [
            "replay", "run", "b1", "--agent-fn", "mod:fn",
            "--api-key", "dai_sk_test", "--base-url", "http://localhost:8000",
        ])

    assert result.exit_code == 0, result.output
    # Only the ONE pending task is submitted, keyed by its task_id (not the agent).
    client.submit_replay_result.assert_called_once()
    kwargs = client.submit_replay_result.call_args.kwargs
    assert kwargs["task_id"] == "rt1"
    assert kwargs["replayed_trace_id"] == "new-trace"


def test_replay_run_dry_run_submits_nothing():
    client = MagicMock()
    client.get_replay_batch.return_value = _batch()

    with patch("decimalai._config._get_client", return_value=client), \
         patch("decimalai.replay.tasks.load_agent_fn", return_value=lambda x: "out"), \
         patch("decimalai.init"):
        result = CliRunner().invoke(cli, [
            "replay", "run", "b1", "--agent-fn", "mod:fn", "--dry-run",
            "--api-key", "dai_sk_test", "--base-url", "http://localhost:8000",
        ])

    assert result.exit_code == 0, result.output
    assert "1 pending task" in result.output
    client.submit_replay_result.assert_not_called()


def _replay(agent_fn, *, arrives, path="mod:fn", scored=None):
    client = MagicMock()
    client.get_replay_batch.return_value = _batch()
    client.submit_replay_result.return_value = scored or {}
    loads = {} if agent_fn is None else {"return_value": agent_fn}
    with patch("decimalai._config._get_client", return_value=client), \
         patch("decimalai.replay.tasks.load_agent_fn", **loads) if agent_fn else patch("decimalai.replay.tasks.logger"), \
         patch("decimalai.replay.tasks._latest_trace_id", return_value="base"), \
         patch("decimalai.replay.tasks._wait_for_new_trace", return_value=arrives), \
         patch("decimalai.init"):
        result = CliRunner().invoke(cli, ["replay", "run", "b1", "--agent-fn", path, "--api-key", "dai_sk_test"])
    return client, result


def test_a_replay_that_recorded_no_run_has_failed():
    """`replay.run()` has always said so; the command counted it as completed and exited 0."""
    client, result = _replay(lambda x: "out", arrives=None)
    assert result.exit_code == 1, result.output
    assert "no run" in result.output and "Failed:     1" in result.output and "Completed:  0" in result.output, result.output
    client.submit_replay_result.assert_called_once_with(task_id="rt1", status="failed")


def test_an_agent_function_that_cannot_be_used_is_a_sentence():
    for path in ("agent", ":", "", "json:", ":run", "json:__name__", "no_such_module:run", "json:no_such_function"):
        client, result = _replay(None, arrives=None, path=path)
        assert isinstance(result.exception, SystemExit) and result.exit_code == 1, (path, repr(result.exception))
        assert "module" in result.output or "not callable" in result.output, (path, result.output)
        client.submit_replay_result.assert_not_called()


def test_a_replay_that_scored_a_fail_has_failed():
    """The page for this command says it exits 1 if any replay fails; one read "✓ … fail", "Failed: 0", exit 0."""
    _, result = _replay(lambda x: "out", arrives="new-trace", scored={"eval_verdict": "fail"})
    assert result.exit_code == 1 and "✗ [1/1] rt1: fail" in result.output, result.output
    assert "Failed:     1" in result.output and "Completed:  1" in result.output, result.output


def test_a_replay_to_look_at_has_not_failed():
    _, result = _replay(lambda x: "out", arrives="new-trace", scored={"eval_verdict": "review"})
    assert result.exit_code == 0 and "✓ [1/1] rt1: review" in result.output, result.output
