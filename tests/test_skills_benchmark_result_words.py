"""What `decimalai skills benchmark` says about a result.

- A run on a skill with no test cases tested nothing. The platform stores it as "fail", and the command
  printed "✓ 0/0 passed · verdict: fail".
- With 8 test cases every other rate ends in .5. The page rounds a half up, Python rounds it to the even
  number: 5 of 8 was "62%" in the terminal and "63%" on the page.
"""
from __future__ import annotations

import pytest

from tests.test_skills_benchmark_case_names import _invoke, _run


def _rates(with_skill, without_skill, delta):
    run = _run()
    run["aggregate_metrics"] = {"pass_rate": {"with_skill": with_skill, "without_skill": without_skill, "delta_pts": delta}}
    return next(line for line in _invoke(run).output.splitlines() if "Pass rate" in line)


def test_a_run_with_no_test_cases_tested_nothing():
    result = _invoke({**_run(), "total_cases": 0, "passed_cases": 0, "overall_verdict": "fail",
                      "aggregate_metrics": {"error": "no test cases defined"}})
    assert result.exit_code == 0, result.output
    assert "Nothing was tested: s has no test cases yet." in result.output
    assert "eval.yaml" in result.output and "http://localhost:3000/skills/s?tab=benchmark" in result.output
    assert "0/0" not in result.output and "verdict" not in result.output


@pytest.mark.parametrize("with_skill, without_skill, delta, said", [
    (0.625, 0.125, 50.0, "63% (with) vs 13% (without) = +50 pts"),
    (0.75, 0.125, 62.5, "75% (with) vs 13% (without) = +63 pts"),
    (0.125, 0.25, -12.5, "13% (with) vs 25% (without) = -12 pts"),   # as Math.round
    (0.29, 0.0, 29.0, "29% (with) vs 0% (without) = +29 pts"),        # 0.29 * 100 is 28.999999999999996
    (0.6667, 0.0, 66.67, "67% (with) vs 0% (without) = +67 pts"),
])
def test_a_half_goes_up_as_on_the_page(with_skill, without_skill, delta, said):
    assert said in _rates(with_skill, without_skill, delta)
