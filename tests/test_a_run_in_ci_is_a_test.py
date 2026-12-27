"""A run recorded while a pull request is checked is a test, not one of the agent's real runs.

Up to 0.31 every run arrived as production, so a test suite in CI counted in an agent's numbers and could
raise an alarm about it. DecimalAI leaves test runs out of both once the agent has real ones.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import decimalai
import decimalai._config as cfg
from decimalai._config import DecimalConfig
from decimalai.schema.common import source_of_a_run

SDK = Path(decimalai.__file__).parent


@pytest.mark.parametrize("ci,source", [
    (None, "production"), ("", "production"), ("false", "production"), ("0", "production"),
    ("true", "test"), ("1", "test"), ("True", "test"),
])
def test_ci_says_so(monkeypatch, ci, source):
    monkeypatch.delenv("CI", raising=False)
    if ci is not None:
        monkeypatch.setenv("CI", ci)
    assert source_of_a_run().value == source


@pytest.mark.parametrize("ci,source", [("true", "test"), ("false", "production")])
def test_a_run_says_it(monkeypatch, ci, source):
    monkeypatch.setenv("CI", ci)
    sent = []
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key="dai_sk_test", base_url="http://127.0.0.1:9"))
    monkeypatch.setattr(cfg, "_client", MagicMock())
    monkeypatch.setattr(cfg, "submit_trace", lambda client, run: sent.append(run))
    with decimalai.start_trace("support"):
        pass
    assert [run.source_type.value for run in sent] == [source]


def test_every_framework_asks():
    """No adapter writes the kind of a run itself."""
    writes = [str(path.relative_to(SDK)) for path in SDK.rglob("*.py")
              if re.search(r"source_type\s*=\s*[\"']production[\"'],", path.read_text())]
    asks = [path for path in SDK.rglob("*.py") if "source_type=source_of_a_run()" in path.read_text()]
    assert writes == [] and len(asks) == 8
