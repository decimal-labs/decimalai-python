"""``decimalai._claude_skill_render``: Claude Code's rewrite of a skill body, redone.

The expectations are the bundled CLIs' own output, recorded with the local Messages stub:
claude-agent-sdk 0.2.166 (Claude Code 2.1.299) into
``tests/fixtures/claude_skill_args_2_1_299.json``, and claude-agent-sdk 0.2.195 (Claude Code
2.1.348), which reads ``args`` differently, into
``tests/fixtures/claude_skill_args_2_1_348.json``. Nothing here is what the module was believed
to do. ``tests/native/test_claude_agent_sdk_native.py`` runs the installed CLI on every suite
run and fails when a later CLI rewrites differently.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from skillevaluation import skillfmt

from decimalai import _claude_skill_render as render

_FIXTURES = Path(__file__).parent / "fixtures"
#: Each recording, with the rules (and the split) of the CLI it was recorded from.
RECORDINGS = {
    "2.1.299": (json.loads((_FIXTURES / "claude_skill_args_2_1_299.json").read_text()),
                render.SHELL, render.words),
    "2.1.348": (json.loads((_FIXTURES / "claude_skill_args_2_1_348.json").read_text()),
                render.SPLIT, render.split_words),
}
PLACES = {"skill_dir": "<SKILL_DIR>", "plugin_root": "<PLUGIN_ROOT>",
          "project_dirs": ["<PROJECT_DIR>"], "session_id": "<SESSION_ID>"}


def _cases(key: str):
    return [pytest.param(version, case,
                         id=f"{version}:{repr(case.get('case') or case['args'])[:40]}")
            for version, (fixture, _, _) in RECORDINGS.items() for case in fixture[key]]


@pytest.mark.parametrize("version,case", _cases("words"))
def test_args_split_into_the_words_the_cli_fills_in(version, case):
    """What each CLI fills $0, $1, ... with: its words, a word-starting '!' escaped."""
    _, _, split = RECORDINGS[version]
    assert [render._escape_bang(w) for w in split(case["args"])] == case["words"]


@pytest.mark.parametrize("version,case", _cases("renders"))
def test_a_body_renders_to_what_the_cli_delivered(version, case):
    frontmatter = yaml.safe_load(case["frontmatter"]) if case["frontmatter"] else {}
    names = render.argument_names(frontmatter)
    args = case["args"] or ""
    got = list(render.renderings("\n" + case["body"], args, names=names, **PLACES))
    if "${CLAUDE_EFFORT}" in case["body"]:
        # The effort level is the CLI's to know: such a body is never matched.
        assert got == []
        return
    want = skillfmt.body_sha256(case["delivered"])
    assert want in {skillfmt.body_sha256(out) for out in got}
    # ...and by that CLI's own rules, not only through the other CLI's.
    _, cli, _ = RECORDINGS[version]
    own = [render.render("\n" + case["body"], args, ws, names=names, cli=c,
                         skill_dir="<SKILL_DIR>", plugin_root="<PLUGIN_ROOT>",
                         project_dir="<PROJECT_DIR>", session_id="<SESSION_ID>")
           for c, ws in render.readings(args) if c == cli]
    assert want in {skillfmt.body_sha256(out) for out in own if out is not None}


def _fill(body: str, args: str, names=()) -> str:
    return render.fill(body, args, render.words(args), names)


def _fill_split(body: str, args: str, names=()) -> str:
    return render.fill(body, args, render.split_words(args), names, cli=render.SPLIT)


class TestFill:
    def test_words_are_numbered_from_zero(self):
        assert _fill("$0 then $1", "alpha beta") == "alpha then beta"

    def test_a_number_past_the_last_word_is_left_as_written(self):
        # Nothing was filled, so the args are appended, as to a body with no placeholder.
        assert _fill("Late fee: $12.", "a b c") == "Late fee: $12.\n\nARGUMENTS: a b c"

    def test_a_price_is_filled_when_there_are_enough_words(self):
        words = " ".join(f"w{i}" for i in range(12)) + " a b"
        assert _fill("Late fee: $12.", words) == "Late fee: a."

    def test_a_call_without_args_still_rewrites_the_body(self):
        assert _fill("[$ARGUMENTS] \\$1 $1", "") == "[] $1 $1"

    def test_args_are_appended_only_to_a_body_that_took_none(self):
        assert _fill("No placeholder.", "7 days") == "No placeholder.\n\nARGUMENTS: 7 days"
        assert _fill("Days: $0.", "7 days") == "Days: 7."
        assert _fill("No placeholder.", "") == "No placeholder."

    def test_a_digit_or_letter_after_the_number_is_not_a_placeholder(self):
        assert _fill("$1st $0_x $10 $1", "a b") == "$1st $0_x $10 b"

    def test_an_escaped_placeholder_loses_its_backslash_and_stays(self):
        assert _fill("\\$0 \\$ARGUMENTS \\\\$0", "x") == "$0 $ARGUMENTS \\\\x"

    def test_argument_names_from_the_frontmatter(self):
        names = render.argument_names({"arguments": ["city", "date", "7", " "]})
        assert names == ["city", "date"]
        assert render.argument_names({"arguments": "city date"}) == ["city", "date"]
        assert _fill("$city on $date, $cityx", "Paris", names) == "Paris on , $cityx"

    def test_a_value_cannot_start_a_shell_command(self):
        assert _fill("$0 / $ARGUMENTS", "!x `!y`") == "\\!x / \\!x ` \\!y`"
        assert render.appended("!urgent now") == "ARGUMENTS: \\!urgent now"

    def test_a_dollar_inside_a_value_is_never_read_as_a_placeholder(self):
        assert _fill("$0 and $ARGUMENTS", "$1") == "$1 and $1"


class TestRender:
    def test_the_variables_after_the_arguments(self):
        out = render.render("${CLAUDE_SKILL_DIR}/x $0 ${CLAUDE_SESSION_ID}", "a", ["a"],
                            skill_dir="/s", session_id="sid")
        assert out == "/s/x a sid"

    def test_a_variable_with_no_known_value_is_no_rendering(self):
        assert render.render("${CLAUDE_PLUGIN_ROOT}", "", []) is None
        assert render.render("${CLAUDE_PLUGIN_DATA}", "", []) is None

    def test_inline_shell_is_no_rendering(self):
        assert render.render("Today: !`date`", "", []) is None
        assert render.render("```!\nls\n```", "", []) is None


class TestWords:
    def test_quotes_group_and_an_unclosed_quote_runs_to_the_end(self):
        assert render.words('say "hello world" ok') == ["say", "hello world", "ok"]
        assert render.words("the customer's order is late") == [
            "the", "customer's order is late"]

    def test_the_first_command_only(self):
        assert render.words("a b; c d") == ["a", "b"]
        assert render.words("order #12 is late") == ["order"]

    def test_a_parser_with_no_command_falls_back_to_whitespace(self):
        assert render.words("#12 is late") == ["#12", "is", "late"]
        assert render.words("for x") == ["for", "x"]

    def test_both_splits_are_candidates(self):
        assert render.candidate_words("a $5 b") == [["a", "b"], ["a", "$5", "b"]]
        assert render.candidate_words("a b") == [["a", "b"]]


class TestTheNewerCli:
    """Claude Code 2.1.348 (claude-agent-sdk 0.2.195): the rules that differ."""

    def test_only_one_digit_is_a_placeholder(self):
        words = " ".join(f"w{i}" for i in range(13))
        assert _fill_split("$0 $9 $10 $12 $01 $ARGUMENTS[12]", words) == "w0 w9 $10 $12 $01 w12"
        # The older CLI read every number.
        assert _fill("$0 $9 $10 $12 $01", words) == "w0 w9 w10 w12 w1"

    def test_a_price_is_left_as_written(self):
        assert _fill_split("Costs $1.50, $1,000 or US$1.", "a b") == (
            "Costs $1.50, $1,000 or US$1.\n\nARGUMENTS: a b")
        assert _fill_split("A$1 (AU$1) éU$1", "a b").startswith("A$1 (AU$1) éU$1\n")

    def test_what_only_looks_like_a_price_is_filled(self):
        assert _fill_split("$1. $1,5 $1,0000 $1/2 x$1 USD$1 aU$1 _A$1", "a b") == (
            "b. b,5 b,0000 b/2 xb USDb aUb _Ab")

    def test_named_and_indexed_placeholders_are_not_prices(self):
        assert _fill_split("US$city.50 $ARGUMENTS[1].5", "Lisbon x", ["city"]) == (
            "USLisbon.50 x.5")

    def test_both_clis_readings_are_candidates(self):
        assert render.readings("it's late") == [
            (render.SHELL, ["it's late"]), (render.SHELL, ["it's", "late"]),
            (render.SPLIT, ["it's", "late"])]
        assert render.readings('x="a b" y') == [
            (render.SHELL, ["y"]), (render.SHELL, ['x="a', 'b"', "y"]),
            (render.SPLIT, ["x=a b", "y"]), (render.SPLIT, ['x="a', 'b"', "y"])]


class TestSplitWords:
    def test_blanks_split_and_shell_syntax_is_plain_text(self):
        assert render.split_words("a; b | c && (d) #e $5 `f`\nif x=1") == [
            "a;", "b", "|", "c", "&&", "(d)", "#e", "$5", "`f`", "if", "x=1"]

    def test_args_are_trimmed_first(self):
        assert render.split_words("  a b  ") == ["a", "b"]
        assert render.split_words("a b") == ["a b"]

    def test_closed_quotes_group_anywhere_in_a_word(self):
        assert render.split_words('say "hello world" ok \'a b\'c x="d e" ""') == [
            "say", "hello world", "ok", "a bc", "x=d e", ""]

    def test_a_quote_with_no_partner_is_plain_mid_word(self):
        assert render.split_words("the customer's order is late") == [
            "the", "customer's", "order", "is", "late"]
        assert render.split_words("it's a 'test' ok") == ["its a test'", "ok"]

    def test_a_quote_with_no_partner_starting_a_word_takes_the_rest(self):
        assert render.split_words('a "b \'c d\' e ') == ["a", "\"b 'c d' e"]

    def test_backslashes(self):
        assert render.split_words(r"a\ b c\'d e\\f g\nh i\_j k\$l m\é") == [
            "a b", "c'd", "e\\f", "g\\nh", "i\\_j", "k$l", "mé"]
        assert render.split_words("a\\\nb c\\") == ["ab", "c\\"]
        assert render.split_words(r'"a\"b\\" c') == ['a\\"b\\\\', "c"]
