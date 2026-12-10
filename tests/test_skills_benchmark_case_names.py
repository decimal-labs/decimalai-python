"""`decimalai skills benchmark` lists each failing case by the name its author gave it.

Up to 0.29.8 the "Failing cases" list printed the first 12 characters of each case's ID, so a
reader couldn't tell which case failed without opening the report. A hosted run on 2026-12-10
printed `✗ a35ffc80-9d3  outcome=fail_kept` for the case named `csv_export` in the skill's
eval.yaml. Each result the run endpoint sends carries that name as `case_name`; the ID is only
the fallback for a result with no name.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from decimalai.cli.main import cli

CASE_ID = "a35ffc80-9d3f-4c1e-8f0a-2b7d6e5c4a19"


def _run(*results):
    return {
        "id": "new-run", "triggered_by": "cli", "completed_at": "2026-12-10T22:40:00+00:00",
        "overall_verdict": "mixed", "passed_cases": 9, "total_cases": 10,
        "aggregate_metrics": {"pass_rate": {"with_skill": 0.9, "without_skill": 0.4, "delta_pts": 50.0}},
        "results": list(results),
    }


def _response(payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _invoke(run):
    """Sync answers fine and the run request answers with `run`."""
    client = MagicMock()
    client._http.post.side_effect = [_response({"results": []}), _response(run)]
    client._http.get.return_value = _response({"runs": []})
    runner = CliRunner()
    with runner.isolated_filesystem():
        os.makedirs("skills/s")
        with open("skills/s/SKILL.md", "w", encoding="utf-8") as f:
            f.write("---\nname: s\n---\n\n# Body\nLong enough body for the command.")
        with patch("decimalai.cli.main._make_client", return_value=client):
            return runner.invoke(cli, ["skills", "benchmark", "skills/s", "--api-key", "k",
                                       "--base-url", "http://localhost:8000"])


class TestFailingCasesAreListedByName:
    def test_a_failing_case_is_listed_by_its_eval_yaml_name(self):
        result = _invoke(_run({"test_case_id": CASE_ID, "case_name": "csv_export", "outcome": "fail_kept"}))
        assert result.exit_code == 0, result.output
        assert "Failing cases (1):\n    ✗ csv_export  outcome=fail_kept\n" in result.output
        assert "a35ffc80" not in result.output

    @pytest.mark.parametrize("unnamed", [
        {},                    # a server that sends no name
        {"case_name": None},
        {"case_name": ""},
    ])
    def test_a_case_with_no_name_falls_back_to_its_id(self, unnamed):
        result = _invoke(_run({"test_case_id": CASE_ID, "outcome": "fail_kept", **unnamed}))
        assert result.exit_code == 0, result.output
        assert "    ✗ a35ffc80-9d3  outcome=fail_kept\n" in result.output

    def test_a_name_reaches_the_terminal_with_no_control_characters(self):
        # eval.yaml takes any non-empty string as a name, escape sequences included.
        result = _invoke(_run({"test_case_id": CASE_ID, "case_name": "csv_export\x1b[2J‮",
                               "outcome": "flip_to_fail"}))
        assert result.exit_code == 0, result.output
        assert "    ✗ csv_export [2J  outcome=flip_to_fail\n" in result.output
        assert "\x1b" not in result.output and "‮" not in result.output
