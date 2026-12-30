"""Regression tests for score parsing through the public CLI."""

from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from decimalai.cli import main


@pytest.mark.parametrize("invalid_score", ["quality", "quality=high", "=0.9", "quality=nan", "quality=inf", "quality="])
def test_eval_push_rejects_invalid_score_before_creating_client(monkeypatch, invalid_score):
    make_client = Mock()
    monkeypatch.setattr(main, "_make_client", make_client)

    result = CliRunner().invoke(main.cli, ["eval", "push", "trace-id", "--score", invalid_score])

    assert result.exit_code == 2
    assert "'--score'" in result.stderr
    assert f"{invalid_score!r} is not name=value with a number" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    make_client.assert_not_called()


def test_eval_push_no_scores_does_not_create_client(monkeypatch):
    make_client = Mock()
    monkeypatch.setattr(main, "_make_client", make_client)

    result = CliRunner().invoke(main.cli, ["eval", "push", "trace-id"])

    assert result.exit_code == 1
    assert result.stderr == "Error: at least one --score name=value is required\n"
    make_client.assert_not_called()


def test_eval_push_preserves_valid_scores(monkeypatch):
    client = Mock()
    monkeypatch.setattr(main, "_make_client", Mock(return_value=client))

    result = CliRunner().invoke(
        main.cli,
        ["eval", "push", "trace-id", "--score", "quality=0.9", "--score", "cost=1"],
    )

    assert result.exit_code == 0
    client.push_eval_scores.assert_called_once_with(
        "trace-id",
        source="cli",
        scores=[{"name": "quality", "score": 0.9}, {"name": "cost", "score": 1.0}],
    )
    client.close.assert_called_once_with()
