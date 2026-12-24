"""`decimalai skills benchmark` waits for a hosted run instead of calling it failed.

The run endpoint answers only when the whole run has finished, about 80 s for ten cases.
Until 2026-12-09 the command gave up after the client's 30 s and printed "✗ Benchmark
failed: The read operation timed out" for runs that finished on DecimalAI and counted
against the month's runs. Now it waits longer and, when the connection closes first (a
timeout, or the edge's 524 after 100 s), follows the run on the results endpoint.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import httpx
from click.testing import CliRunner

from decimalai.cli import main as cli_main
from decimalai.cli.main import cli

OLD = {"id": "old-run", "triggered_by": "cli", "completed_at": "2026-12-08T10:00:00+00:00"}
NEW_PENDING = {"id": "new-run", "triggered_by": "cli", "completed_at": None,
               "overall_verdict": "pending", "passed_cases": 0, "total_cases": 10}
NEW_DONE = {
    "id": "new-run", "triggered_by": "cli", "completed_at": "2026-12-09T09:46:25+00:00",
    "overall_verdict": "mixed", "passed_cases": 9, "total_cases": 10,
    "aggregate_metrics": {"pass_rate": {"with_skill": 0.9, "without_skill": 0.4, "delta_pts": 50.0}},
    "results": [],
}


def _response(payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _write_skill_dir(path="skills/s"):
    os.makedirs(path)
    with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write("---\nname: s\n---\n\n# Body\nLong enough body for the command.")


def _reads(before, after, details):
    """GET handler: the first list read is the snapshot taken before the run request, every
    later one sees `after`; a run's own read pops its states in order, then repeats the last."""
    lists = {"n": 0}

    def get(path, params=None, **_):
        if path.endswith("/benchmark/results"):
            lists["n"] += 1
            return _response({"runs": before if lists["n"] == 1 else after})
        states = details[path.rsplit("/", 1)[1]]
        return _response({"run": states.pop(0) if len(states) > 1 else states[0]})

    return get


def _client(run_outcome, get):
    """Sync answers fine; the run request gives `run_outcome` (a response, or raises it)."""
    client = MagicMock()
    client._http.post.side_effect = [_response({"results": []}), run_outcome]
    client._http.get.side_effect = get
    return client


def _invoke(client):
    runner = CliRunner()
    with runner.isolated_filesystem():
        _write_skill_dir()
        with patch("decimalai.cli.main._make_client", return_value=client), \
                patch("decimalai.cli.main.time.sleep"):
            return runner.invoke(cli, ["skills", "benchmark", "skills/s", "--api-key", "k",
                                       "--base-url", "http://localhost:8000"])


def _run_requests(client):
    return [c for c in client._http.post.call_args_list if c.args[0].endswith("/benchmark/run")]


class TestFollowsARunTheConnectionOutlived:
    def test_a_timeout_follows_the_run_to_its_result(self):
        client = _client(httpx.ReadTimeout("The read operation timed out"),
                         _reads([OLD], [NEW_PENDING, OLD], {"new-run": [NEW_PENDING, NEW_PENDING, NEW_DONE]}))
        result = _invoke(client)
        assert result.exit_code == 0, result.output
        assert "Benchmark failed" not in result.output
        assert "The connection closed before the run finished" in result.output
        assert "9/10 passed" in result.output
        assert "+50 pts" in result.output
        # One run asked for, never a second: each run counts against the plan.
        assert len(_run_requests(client)) == 1

    def test_the_edges_524_is_followed_too(self):
        client = _client(_response({}, status_code=524),
                         _reads([OLD], [NEW_DONE, OLD], {"new-run": [NEW_DONE]}))
        result = _invoke(client)
        assert result.exit_code == 0, result.output
        assert "HTTP 524" in result.output
        assert "9/10 passed" in result.output
        assert len(_run_requests(client)) == 1

    def test_a_run_already_there_is_not_taken_for_the_new_one(self):
        # The only finished run is one from before the request: it must not be reported.
        client = _client(httpx.ReadTimeout("timed out"), _reads([OLD], [OLD], {}))
        with patch.object(cli_main, "_BENCHMARK_FIND_RUN_S", 0.0):
            result = _invoke(client)
        assert result.exit_code == 1
        assert "Couldn't find the run on DecimalAI" in result.output
        assert "Check there before you run it again" in result.output
        assert "http://localhost:3000/skills/s?tab=benchmark" in result.output
        assert "9/10 passed" not in result.output

    def test_a_run_from_the_dashboard_is_not_taken_for_this_one(self):
        dashboard = dict(NEW_DONE, id="dash-run", triggered_by="manual")
        client = _client(httpx.ReadTimeout("timed out"), _reads([OLD], [dashboard, OLD], {}))
        with patch.object(cli_main, "_BENCHMARK_FIND_RUN_S", 0.0):
            result = _invoke(client)
        assert result.exit_code == 1
        assert "Couldn't find the run" in result.output

    def test_a_run_that_does_not_finish_in_time_says_where_to_look(self):
        client = _client(httpx.ReadTimeout("timed out"),
                         _reads([OLD], [NEW_PENDING, OLD], {"new-run": [NEW_PENDING]}))
        with patch.object(cli_main, "_BENCHMARK_FINISH_RUN_S", 0.0):
            result = _invoke(client)
        assert result.exit_code == 1
        assert "The run hasn't finished after" in result.output
        assert "It may still be going: http://localhost:3000/skills/s?tab=benchmark" in result.output
        assert "Check there before you run it again" in result.output
        assert len(_run_requests(client)) == 1

    def test_runs_that_cannot_be_read_are_not_guessed_at(self):
        # The snapshot before the request failed, so a new run can't be told from an old one.
        def get(path, params=None, **_):
            return _response({}, status_code=500)

        client = _client(httpx.ReadTimeout("timed out"), get)
        result = _invoke(client)
        assert result.exit_code == 1
        assert "couldn't be read to follow it" in result.output
        assert "Check there before you run it again" in result.output
        assert "Benchmark failed" not in result.output


class TestStillFailsWhenNoRunStarted:
    def test_a_503_is_a_failure(self):
        # 503 means the request never reached the backend: nothing to follow.
        unavailable = _response({}, status_code=503)
        unavailable.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server error '503 Service Unavailable'", request=MagicMock(),
            response=httpx.Response(503, request=httpx.Request("POST", "http://localhost:8000")))
        client = _client(unavailable, _reads([OLD], [OLD], {}))
        result = _invoke(client)
        assert result.exit_code == 1
        assert "Benchmark failed" in result.output
        assert "Waiting for its result" not in result.output

    def test_no_connection_is_a_failure(self):
        client = _client(httpx.ConnectError("connection refused"), _reads([OLD], [OLD], {}))
        result = _invoke(client)
        assert result.exit_code == 1
        assert "Benchmark failed: connection refused" in result.output


class TestWaitsLongerForTheAnswer:
    def test_the_run_request_waits_two_minutes_not_thirty_seconds(self):
        client = _client(_response(NEW_DONE), _reads([OLD], [OLD], {}))
        result = _invoke(client)
        assert result.exit_code == 0, result.output
        timeout = _run_requests(client)[0].kwargs["timeout"]
        assert timeout.read == 120.0
        assert timeout.connect == 10.0

    def test_a_quick_answer_prints_as_before(self):
        client = _client(_response(NEW_DONE), _reads([OLD], [OLD], {}))
        result = _invoke(client)
        assert result.exit_code == 0, result.output
        assert "The connection closed" not in result.output
        assert "9/10 passed" in result.output


def test_progress_counts_minutes_from_the_request(capsys):
    """While following, a line each minute, counted from when the request was sent."""
    now = {"t": 0.0}

    def sleep(seconds):
        now["t"] += seconds

    # Pending for a minute of polling (a read every 10 s), then done.
    states = [NEW_PENDING] * 7 + [NEW_DONE]
    client = MagicMock()
    # Every list read here is after the request, so each one shows the new run.
    client._http.get.side_effect = _reads([NEW_PENDING], [NEW_PENDING], {"new-run": states})
    state, run = cli_main._follow_benchmark_run(client, "s", {"old-run"}, started_at=-100.0,
                                                sleep=sleep, clock=lambda: now["t"])
    assert state == "done" and run["passed_cases"] == 9
    out = capsys.readouterr().out
    assert "still running (2 min so far)" in out
    assert out.count("still running") == 1
