"""What a Claude Agent SDK run looks like when its agent does not work alone, asked of the real program.

The scenario (``_scenario_claude_runs``) runs the bundled Claude Code against a stand-in for the API. In
an earlier version of the adapter the run of an agent with a sub-agent held "I have asked, one moment."
as its answer, a request the API refused was a good answer by a model called ``<synthetic>``, and what a
sub-agent wrote was missing from the token counts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import pytest

from ._runner import run_scenario
from ._scenario_claude_runs import (
    ANSWER,
    BACKGROUND,
    COMMAND,
    CONVERSATION,
    DIGGER_REFUSED,
    DIGS,
    FIRST,
    FOUND,
    HELPS,
    NO_TURNS_LEFT,
    ON_THE_WAY,
    REFUSED,
    SECOND,
    SKILL,
    WAIT,
    WAITED_FOR,
)

_result: Dict[str, Any] = {}
AGENTS = {HELPS: "support", DIGS: "digger"}


@pytest.fixture
def ran(tmp_path) -> Dict[str, Any]:
    if not _result:
        (tmp_path / "project").mkdir()
        _result.update(run_scenario("tests.native._scenario_claude_runs:runs", {}, cwd=tmp_path / "project"))
    return _result


@pytest.fixture
def runs(ran) -> Dict[str, Any]:
    """The run of each question, as DecimalAI received it."""
    (session,) = ran["runs"]
    assert session["error"] is None, session["error"]
    traces = {trace["user_input_preview"].strip("«»"): trace for trace in session["traces"]}
    assert len(session["traces"]) == len(traces) and set(traces) == {*ON_THE_WAY, *CONVERSATION}
    return traces


def _calls(run: Dict[str, Any], agent: str) -> List[Dict[str, Any]]:
    return [call for call in run["llm_calls"] if call["agent_name"] == agent]


def _read(call: Dict[str, Any]) -> List[str]:
    """What a call's agent had been told and had said, by the first words of each message."""
    return [str(message["content"])[:25] for message in call["rendered_input"]]


def _written(*runs: Dict[str, Any]) -> Counter:
    out: Counter = Counter()
    for run in runs:
        for call in run["llm_calls"]:
            out[call["agent_name"]] += call["output_tokens"]
    return +out


@pytest.mark.parametrize("question", [q for q in [*ON_THE_WAY, *CONVERSATION] if q not in (REFUSED, NO_TURNS_LEFT)])
def test_a_run_ends_with_the_last_answer_the_caller_got(ran, runs, question):
    answers = ran["notes"]["results"][question]
    if question in (BACKGROUND, COMMAND, DIGGER_REFUSED):  # the program answers, and once more
        assert answers == [WAIT, ANSWER]
    assert (runs[question]["status"], runs[question]["final_output"]) == ("success", answers[-1])
    assert runs[question].get("error_message") is None


def test_each_agent_has_read_what_it_was_told(runs):
    launched, asked = "Async agent launched succ", f"Dig for it: «{BACKGROUND}»"[:25]
    assert [_read(call) for call in _calls(runs[BACKGROUND], "support")] == [
        [HELPS, f"«{BACKGROUND}»"],
        [HELPS, f"«{BACKGROUND}»", "", launched],
        [HELPS, f"«{BACKGROUND}»", "", launched, WAIT, FOUND],
    ]
    assert [_read(call) for call in _calls(runs[BACKGROUND], "digger")] == [
        [DIGS, asked], [DIGS, asked, "", "1\t4312 shipped\n2\t"]]
    # The one that failed was over before the agent's second turn was, and was read after it.
    assert [_read(call)[2:] for call in _calls(runs[DIGGER_REFUSED], "support")] == [
        [], ["", launched], ["", launched, WAIT, "Agent terminated early du"]]
    assert [_read(call)[4:] for call in _calls(runs[COMMAND], "support")] == [[], [], [WAIT, 'Background command "dig" ']]
    # Newer releases of Claude Code put a line of their own above the report.
    [reported] = [call["rendered_input"][3]["content"] for call in _calls(runs[WAITED_FOR], "support")[1:]]
    assert "[Subagent hand-back] Th" in str(reported)


@pytest.mark.parametrize("question, step", [(BACKGROUND, "Agent"), (WAITED_FOR, "Agent"), (SKILL, "Skill")])
def test_a_sub_agents_steps_are_under_the_call_that_started_it(runs, question, step):
    spans = {span["id"]: span for span in runs[question]["spans"]}
    dug = _calls(runs[question], "digger")
    assert dug
    for call in dug:
        assert spans[spans[call["span_id"]]["parent_span_id"]]["name"] == step
    for span in spans.values():
        assert span["ended_at"] <= spans.get(span["parent_span_id"], span)["ended_at"]


def test_what_each_agent_wrote_is_counted_once(ran, runs):
    """20 tokens a request, though the program's own count runs over the whole session."""
    requests = ran["notes"]["requests"]
    for question in ON_THE_WAY:
        asked = Counter({agent: 20 * requests.get(f"{question}: {who}", 0) for who, agent in AGENTS.items()})
        assert _written(runs[question]) == +asked, question
    for question in CONVERSATION:
        assert _written(runs[question]) == Counter(call["agent_name"] for call in runs[question]["llm_calls"] * 20)
    assert sum((_written(runs[question]) for question in CONVERSATION), Counter())["digger"] == 40


def test_a_refused_request_is_a_failed_call_not_an_answer(ran, runs):
    run = runs[REFUSED]
    assert "no such model" in ran["notes"]["raised"][REFUSED]
    assert (run["status"], run.get("final_output")) == ("error", None)
    assert run["error_message"] == "the Claude Agent SDK run ended in an error: API Error: 400 no such model"
    assert [(c["model_name"], c["status"], c["output"]) for c in run["llm_calls"]] == [
        ("support-model", "error", {"error": "API Error: 400 no such model"})]
    assert [c["status"] for c in _calls(runs[DIGGER_REFUSED], "digger")] == ["error"]


def test_a_run_out_of_turns_says_so(runs):
    run = runs[NO_TURNS_LEFT]
    assert (run["status"], run.get("final_output")) == ("error", None)
    assert run["error_message"].endswith("Reached maximum number of turns (1)")
    assert "Read" in [span["name"] for span in run["spans"]]  # asked for, and never answered


def test_a_sub_agent_that_goes_on_into_the_next_question_keeps_its_name(runs):
    (later,) = _calls(runs[SECOND], "digger")
    assert _read(later)[:2] == [DIGS, f"Dig for it: «{FIRST}»"[:25]]
    assert {call["agent_name"] for run in runs.values() for call in run["llm_calls"]} == {"support", "digger"}
