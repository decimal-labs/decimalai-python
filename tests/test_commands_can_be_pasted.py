"""Every command in the public docs runs as it is when pasted.

zsh, a Mac's shell, reads ``#`` as a comment in scripts only. Typed or pasted, ``pip show decimalai
# Version: ...`` asks pip about packages named ``#`` and ``Version:``, and a line that is only a
comment prints "command not found: #". So what a command does goes in the text, or in a table.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: README.md is also the package's page on PyPI.
DOCS = ("README.md", "AGENTS.md", "CONTRIBUTING.md", "examples/README.md")
_SHELL_BLOCK = re.compile(r"^[ \t]*```(?:bash|sh|shell|zsh|console)[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)
_COMMENT = re.compile(r"(?:^|\s)#")


def comments_in(text: str) -> list:
    return [line.strip() for block in _SHELL_BLOCK.findall(text) for line in block.splitlines()
            if _COMMENT.search(line)]


@pytest.mark.parametrize("name", DOCS)
def test_no_shell_command_carries_a_comment(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert _SHELL_BLOCK.search(text), f"{name} has no shell block: is this still the right file?"
    assert comments_in(text) == [], "say it in the text around the block, or in a table"


def test_the_check_sees_a_comment():
    assert comments_in("```bash\npip show decimalai   # the version\n# or\nuv pip list\n```\n") == [
        "pip show decimalai   # the version", "# or"]
    assert comments_in("```python\nx = 1  # one\n```\n\n```bash\necho 'a#b'\n```\n") == []
