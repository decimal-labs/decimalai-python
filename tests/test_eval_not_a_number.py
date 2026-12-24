"""A check whose answer is NaN or infinite gives no score.

``max(0.0, min(1.0, nan))`` is 1.0, so a check that divided by an empty total
(numpy answers NaN there) was recorded as 100%, passed.
"""

from __future__ import annotations

import logging

import pytest

from decimalai.evals import EvalResult, TraceData, eval, run_evals

NAN, INF = float("nan"), float("inf")


def _scores(answer):
    @eval(name="overlap")
    def overlap(trace):
        return answer

    return {s["name"]: (s["score"], s["passed"]) for s in run_evals(TraceData(id="t-1", input="q", output="a", status="success"), [overlap])}


@pytest.mark.parametrize("answer", [NAN, INF, -INF, EvalResult(score=NAN, passed=True), {"overlap": NAN}, {"overlap": EvalResult(score=INF, passed=True)}])
def test_no_number_is_no_score(answer, caplog):
    with caplog.at_level(logging.WARNING):
        assert _scores(answer) == {}
    assert "'overlap'" in caplog.text and "No score was recorded" in caplog.text


def test_the_other_scores_of_the_same_check_stay():
    assert list(_scores({"length": 0.25, "overlap": NAN}).values()) == [(0.25, False)]


@pytest.mark.parametrize("answer, kept", [(0.0, (0.0, False)), (0.5, (0.5, True)), (3, (1.0, True)), (-2.0, (0.0, False)), (True, (1.0, True))])
def test_a_number_is_kept_as_before(answer, kept):
    assert _scores(answer) == {"overlap": kept}
