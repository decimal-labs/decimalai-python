"""The built-in speed and token checks fail only a run that went wrong, as the dashboard's do."""

import pytest

from decimalai.evals import LlmCallView, ToolCallView, TraceData
from decimalai.evals.builtin import _check_latency, _check_token_efficiency


def _run(*, seconds=None, tokens=None, model_calls=1, tool_calls=0):
    return TraceData(
        id="r", input="q", output="a", status="success",
        latency_ms=None if seconds is None else seconds * 1000, total_tokens=tokens,
        llm_calls=[LlmCallView()] * model_calls, tool_calls=[ToolCallView(name="t")] * tool_calls,
    )


@pytest.mark.parametrize("seconds, model_calls, tool_calls, score", [
    (20, 3, 2, 1.0),    # an ordinary agent with tools: it scored 0.0 before
    (60, 1, 0, 1.0),
    (61, 1, 0, 0.0),
    (61, 1, 1, 1.0),
    (61, 0, 0, 0.0),    # a run that recorded no model call made at least one
    (None, 1, 0, 1.0),
])
def test_speed_limit_grows_with_the_run(seconds, model_calls, tool_calls, score):
    assert _check_latency(_run(seconds=seconds, model_calls=model_calls, tool_calls=tool_calls)) == score


@pytest.mark.parametrize("tokens, model_calls, score", [
    (16_500, 4, 1.0), (100_000, 1, 1.0), (100_001, 1, 0.0), (100_001, 2, 1.0), (100_001, 0, 0.0), (None, 1, 1.0),
])
def test_token_limit_grows_with_the_model_calls(tokens, model_calls, score):
    assert _check_token_efficiency(_run(tokens=tokens, model_calls=model_calls)) == score
