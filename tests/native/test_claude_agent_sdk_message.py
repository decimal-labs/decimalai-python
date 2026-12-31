"""A customer's message to a Claude Agent SDK agent is text: it opens no file and runs no command.

Asked of the real program (``_scenario_claude_message``). ``@.env`` in a message put the file's contents in
the prompt, with ``tools=[]`` and no settings too, and so did any other path the program could read.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest

from ._runner import run_scenario
from ._scenario_claude_message import (
    ASKED,
    COMMANDED,
    COMMAND_BODY,
    ELSEWHERE,
    IN_HOME,
    IN_PROJECT,
    LATER,
    OPENED,
)

_given: Dict[str, Any] = {}


@pytest.fixture
def given(tmp_path) -> Dict[str, Any]:
    if not _given:
        (tmp_path / "project").mkdir()
        _given.update(run_scenario("tests.native._scenario_claude_message:messages", {}, cwd=tmp_path / "project"))
    return _given


def _files(text: str) -> list:
    return [content for content in (IN_PROJECT, IN_HOME, ELSEWHERE) if content in text]


@pytest.mark.parametrize("case", [ASKED, LATER])
def test_a_message_that_names_files_does_not_open_them(given, case):
    assert given[case]["message"] in given[case]["model"]
    assert _files(given[case]["model"]) == []


def test_a_program_can_let_messages_open_files(given):
    """And without this one the test above could pass because the program had stopped opening files."""
    assert _files(given[OPENED]["model"]) == [IN_PROJECT, IN_HOME, ELSEWHERE]


def test_a_message_that_starts_with_a_slash_is_not_a_command(given):
    assert given[COMMANDED]["message"] in given[COMMANDED]["model"]
    assert COMMAND_BODY not in given[COMMANDED]["model"]
