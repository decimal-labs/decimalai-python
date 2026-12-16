"""What Claude Code does to a skill's body before the model reads it.

The Claude Agent SDK hook (:mod:`decimalai.claude_agent_sdk`) sees the body the CLI handed
the model and names its version by hashing it against the lock. That fails whenever the CLI
rewrote the body first, and it rewrites it on every load: it fills the skill's argument
placeholders (``$0``, ``$1``, ..., ``$ARGUMENTS``) with the ``Skill`` call's ``args``, and its
path and session variables with their values. A body that says a box costs $1, loaded with a
two-word ``args``, reaches the model with ``$1`` replaced by the second word, and its hash is
no version's.

:func:`renderings` redoes that rewrite on a stored body, so the hook can check that the
delivered body is exactly what the locked version becomes. Claude Code changed how it reads
``args`` between claude-agent-sdk 0.2.191 and 0.2.195, and either may be installed, so the
renderings of both are candidates (:data:`SHELL` before, :data:`SPLIT` after). What it
reproduces, measured against the bundled CLIs of claude-agent-sdk 0.2.166 (Claude Code
2.1.299) and 0.2.195 (Claude Code 2.1.348) with the local Messages stub, and one
claude-haiku-4-5 run on the first:

* **The arguments, on every load.** A call without ``args`` is filled with the empty string,
  so ``$ARGUMENTS`` disappears and ``\\$1`` loses its backslash then too. In this order:
  ``\\$`` before a digit, ``ARGUMENTS`` or an argument name becomes a plain ``$``; each name
  the frontmatter's ``arguments`` declares (``$city``), longest first, becomes its word, or
  nothing when there are too few words; ``$ARGUMENTS[N]`` and ``$N`` (0-based, not followed
  by a letter, digit or ``_``) become word N, or stay as written when there is no word N;
  ``$ARGUMENTS`` becomes the whole ``args``. A body none of that changed gets
  ``"\\n\\nARGUMENTS: <args>"`` appended when ``args`` is not empty. In every filled-in value
  a ``!`` that starts a word gets a backslash, so an argument cannot start a shell command.
  The newer CLI fills ``$N`` only for one digit, ``$0`` to ``$9``, and leaves one that reads
  as a price as written: followed by a point and a digit (``$1.50``) or by a comma and three
  digits (``$1,000``), or after one or two capital letters that start a word (``US$1``).
* **Then the variables:** ``${CLAUDE_PLUGIN_ROOT}``, ``${CLAUDE_PROJECT_DIR}`` (the working
  directory, symlinks resolved), ``${CLAUDE_SKILL_DIR}`` (the folder the delivery's header
  names) and ``${CLAUDE_SESSION_ID}``.

Not reproduced, so a body that uses one is never matched: ``${CLAUDE_PLUGIN_DATA}``,
``${CLAUDE_EFFORT}`` and inline shell (``!`cmd```), whose output only the CLI saw.

The older CLI takes the words from its own bash parser: it reads ``args`` as a command line,
and the words of its first command are the arguments. :func:`words` follows that parser as far
as it was measured (``tests/fixtures/claude_skill_args_2_1_299.json``). The newer one trims
``args`` and splits it on spaces, tabs and line breaks, with quotes grouping words
(:func:`split_words`, ``tests/fixtures/claude_skill_args_2_1_348.json``). On an ``args`` a CLI
reads differently the result is only a wrong candidate. That costs coverage, never
correctness: the hook names a version only when a rendering is the delivered body byte for
byte, so a split this module gets wrong leaves the activation without a version, and never
gives it a wrong one.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

#: What the CLI's JavaScript regular expressions mean by ``\\s`` (and ``trim()`` strips).
_JS_SPACE_CHARS = ("\t\n\v\f\r   " + "".join(chr(c) for c in range(0x2000, 0x200B))
                   + "    　﻿")
_JS_SPACE = re.compile("[" + re.escape(_JS_SPACE_CHARS) + "]+")
_WORD_CHAR = "[A-Za-z0-9_]"  # JavaScript's \w: ASCII only

#: The CLI's own markers: a ``$`` no later pattern may read, and the brackets around a
#: filled-in value. Either one in a body or a value becomes U+FFFD first.
_DOLLAR = "￿"
_MARK = "￾"
_REPLACED = "�"

_BANG = re.compile("(?:^|(?<=[" + re.escape(_JS_SPACE_CHARS) + "]))!")

#: How a CLI reads ``args``. ``SHELL``: Claude Code up to claude-agent-sdk 0.2.191 (measured
#: on 0.2.166, Claude Code 2.1.299), whose words come from its bash parser and whose ``$N`` is
#: any number. ``SPLIT``: Claude Code by claude-agent-sdk 0.2.195 (Claude Code 2.1.348), whose
#: words are ``args`` split on blanks and whose ``$N`` is one digit and never a price.
SHELL, SPLIT = "shell", "split"

#: An ``args`` longer than this, in UTF-16 code units, is not parsed, only split (``SHELL``).
_MAX_PARSED = 10_000

#: ``$N`` to the older CLI, and to the newer one: one digit, not followed by a point and a
#: digit (``$1.50``) or by a comma and three digits (``$1,000``).
_ANY_NUMBER = re.compile(r"\$([0-9]+)(?!" + _WORD_CHAR + ")")
_ONE_DIGIT = re.compile(r"\$([0-9])(?!" + _WORD_CHAR + r"|\.[0-9]|,[0-9]{3}(?![0-9]))")

#: The variables only the CLI knows the value of.
_OPAQUE = re.compile(r"\$\{(?:CLAUDE_PLUGIN_DATA|CLAUDE_EFFORT)\}")
#: Inline shell, which the CLI runs and replaces with its output.
_SHELL = re.compile("```!|(?:^|(?<=[" + re.escape(_JS_SPACE_CHARS) + "]))!`[^`]+`")


def _clean(text: str) -> str:
    return text.replace(_DOLLAR, _REPLACED).replace(_MARK, _REPLACED)


def _escape_bang(text: str) -> str:
    """A filled-in value as the CLI writes it: no ``!`` starts a word or touches a backtick."""
    text = text.replace("`!", "` !").replace("!`", "! `")
    return _BANG.sub(lambda _: "\\!", text)


def appended(args: str) -> str:
    """The text the CLI appends to a body none of whose placeholders it filled:
    ``"ARGUMENTS: <args>"``, after a blank line."""
    return "ARGUMENTS: " + _escape_bang(_clean(args))


def argument_names(frontmatter: Optional[Mapping[str, Any]]) -> List[str]:
    """The names a skill's frontmatter ``arguments`` gives its words (``$city`` is word 0
    when the list starts with ``city``): a list, or one string split on whitespace. A blank
    name or one made of digits is no name."""
    raw = frontmatter.get("arguments") if isinstance(frontmatter, Mapping) else None
    if isinstance(raw, str):
        raw = _JS_SPACE.split(raw)
    if not isinstance(raw, list):
        return []
    return [n for n in raw if isinstance(n, str) and n.strip(_JS_SPACE_CHARS)
            and not re.fullmatch("[0-9]+", n)]


def _after_capitals(text: str, at: int) -> bool:
    """Whether the ``$`` at ``text[at]`` follows one or two capital letters that start a word,
    as in ``US$1`` or ``A$1``: a currency to the newer CLI, not a placeholder."""
    start = at
    while start > 0 and at - start < 3 and "A" <= text[start - 1] <= "Z":
        start -= 1
    return 1 <= at - start <= 2 and (start == 0 or not re.match(_WORD_CHAR, text[start - 1]))


def fill(body: str, args: str, words: Sequence[str], names: Sequence[str] = (), *,
         cli: str = SHELL) -> str:
    """``body`` with its argument placeholders filled from ``args`` split into ``words``, by
    the rules of ``cli`` (:data:`SHELL` or :data:`SPLIT`)."""
    text = _clean(body)
    filled = False

    def value(word: Optional[str]) -> str:
        return _MARK + _escape_bang(_clean(word or "")).replace("$", _DOLLAR) + _MARK

    def word(i: int) -> Optional[str]:
        return words[i] if i < len(words) else None

    named = sorted(((n, i) for i, n in enumerate(names) if n), key=lambda p: -len(p[0]))
    guard = "|".join(["[0-9]", "ARGUMENTS"]
                     + [re.escape(n) + r"(?![\[A-Za-z0-9_])" for n, _ in named])
    text = re.sub(r"(?<!\\)\\\$(?=" + guard + ")", lambda _: _DOLLAR, text)
    for name, i in named:
        text, n = re.subn(r"\$" + re.escape(name) + r"(?![\[A-Za-z0-9_])",
                          lambda _, i=i: value(word(i)), text)
        filled = filled or n > 0

    def by_index(m: "re.Match[str]") -> str:
        nonlocal filled
        w = word(int(m.group(1)))
        if w is None:
            return _DOLLAR + m.group(0)[1:]
        filled = True
        return value(w)

    def positional(m: "re.Match[str]") -> str:
        nonlocal filled
        w = word(int(m.group(1)))
        if w is None or (cli == SPLIT and _after_capitals(m.string, m.start())):
            return m.group(0)
        filled = True
        return value(w)

    text = re.sub(r"\$ARGUMENTS\[([0-9]+)\]", by_index, text)
    text = (_ONE_DIGIT if cli == SPLIT else _ANY_NUMBER).sub(positional, text)
    if "$ARGUMENTS" in text:
        text = text.replace("$ARGUMENTS", value(args))
        filled = True
    if not filled and args:
        text += "\n\n" + appended(args)
    return text.replace(_DOLLAR, "$").replace(_MARK, "")


def render(body: str, args: str, words: Sequence[str], *, names: Sequence[str] = (),
           skill_dir: Optional[str] = None, plugin_root: Optional[str] = None,
           project_dir: Optional[str] = None,
           session_id: Optional[str] = None, cli: str = SHELL) -> Optional[str]:
    """What the CLI hands the model for ``body`` (the header aside), or None when the body
    uses something only the CLI knows (see the module docstring)."""
    text = fill(body, args, words, names, cli=cli)
    for var, val in (("${CLAUDE_PLUGIN_ROOT}", plugin_root),
                     ("${CLAUDE_PROJECT_DIR}", project_dir)):
        if var in text:
            if val is None:
                return None
            text = text.replace(var, val)
    if _OPAQUE.search(text):
        return None
    for var, val in (("${CLAUDE_SKILL_DIR}", skill_dir), ("${CLAUDE_SESSION_ID}", session_id)):
        if var in text:
            if val is None:
                return None
            text = text.replace(var, val)
    if _OPAQUE.search(text) or _SHELL.search(text):
        return None
    return text


def renderings(body: str, args: str, *, names: Sequence[str] = (),
               skill_dir: Optional[str] = None, plugin_root: Optional[str] = None,
               project_dirs: Iterable[Optional[str]] = (None,),
               session_id: Optional[str] = None) -> Iterator[str]:
    """Every rendering of ``body`` a CLI may have delivered for ``args``: one per way of
    reading ``args`` (:func:`readings`) and per candidate project directory."""
    seen = set()
    project_dirs = list(project_dirs)
    for cli, ws in readings(args):
        for project_dir in project_dirs:
            out = render(body, args, ws, names=names, skill_dir=skill_dir,
                         plugin_root=plugin_root, project_dir=project_dir,
                         session_id=session_id, cli=cli)
            if out is not None and out not in seen:
                seen.add(out)
                yield out


# ── the words ────────────────────────────────────────────────────────────────


def readings(args: str) -> List[Tuple[str, List[str]]]:
    """Each way a CLI may have read ``args``, as ``(cli, words)``: the older CLI's
    :func:`candidate_words`, then the newer one's :func:`split_words` and, when that is a
    different list, a plain split on whitespace."""
    out = [(SHELL, ws) for ws in candidate_words(args)]
    split = split_words(args)
    out.append((SPLIT, split))
    plain = _split(args)
    if plain != split:
        out.append((SPLIT, plain))
    return out


def candidate_words(args: str) -> List[List[str]]:
    """:func:`words`, then a plain split on whitespace when that is a different list."""
    first = words(args)
    out = [first]
    plain = _split(args)
    if plain != first:
        out.append(plain)
    return out


#: What the newer CLI splits ``args`` on, once it is trimmed.
_SPLIT_BLANK = " \t\n\r"


def split_words(args: str) -> List[str]:
    """The words the newer CLI (:data:`SPLIT`) fills ``$0``, ``$1``, ... with: ``args``
    trimmed, then split on spaces, tabs and line breaks.

    A closed pair of quotes, anywhere in a word, adds its text without the quotes; inside
    double quotes a backslash keeps the next character from closing them, and both stay. A
    quote with no partner is a plain character, except at the start of a word: that word is
    then the rest of ``args`` as written. Outside quotes a backslash before a line break is
    dropped with it, and one before a letter, digit or ``_`` or at the very end stays; before
    anything else it is dropped and the next character kept, so ``\\ `` is a space in a word.
    """
    text = args.strip(_JS_SPACE_CHARS)
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] in _SPLIT_BLANK:
            i += 1
            continue
        word: List[str] = []
        started = False
        while i < n and text[i] not in _SPLIT_BLANK:
            c = text[i]
            if c in "'\"":
                end = _closing_quote(text, i)
                if end is None and not started:
                    out.append(text[i:])
                    return out
                if end is not None:
                    word.append(text[i + 1:end])
                    started = True
                    i = end + 1
                    continue
            elif c == "\\" and i + 1 < n:
                following = text[i + 1]
                if following == "\n":
                    i += 2
                    continue
                if not re.match(_WORD_CHAR, following):
                    word.append(following)
                    started = True
                    i += 2
                    continue
            word.append(c)
            started = True
            i += 1
        if started:
            out.append("".join(word))
    return out


def _closing_quote(text: str, i: int) -> Optional[int]:
    """Where the quote at ``text[i]`` closes, or None when nothing closes it."""
    quote, j = text[i], i + 1
    while j < len(text):
        if text[j] == quote:
            return j
        j += 2 if quote == '"' and text[j] == "\\" else 1
    return None


def words(args: str) -> List[str]:
    """The words the older CLI (:data:`SHELL`) fills ``$0``, ``$1``, ... with: its parser's
    words of the first command in ``args``, or, when that finds none, ``args`` split on
    whitespace."""
    if not args or not args.strip(_JS_SPACE_CHARS):
        return []
    parsed = _first_command(args) if len(args.encode("utf-16-le")) // 2 <= _MAX_PARSED else []
    return parsed if parsed else _split(args)


def _split(args: str) -> List[str]:
    return [w for w in _JS_SPACE.split(args) if w]


#: Unquoted, these are operators rather than word characters.
_OPERATORS = set(";&|<>()\n")
_BLANK = set(" \t\r\v\f")
#: At the start of a command these are syntax, not a word, and the command starts after them.
_SKIPPED_KEYWORDS = {"!", "if", "then", "else", "elif", "fi", "do", "done", "while", "until",
                     "esac", "{", "}"}
#: ``for x`` and ``select x`` are skipped together with their variable.
_LOOP_KEYWORDS = {"for", "select"}
#: Words the parser does not read as a plain command; it then finds no words.
_NO_COMMAND = {"case", "function", "[[", "unset", "unsetenv"}
#: A declaration is its keyword alone.
_DECLARATIONS = {"export", "declare", "typeset", "readonly", "local"}
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\+?=")

#: Part kinds: plain text, a quoted string, an expansion ($x, ${x}, $((x)), $'x'), and a
#: command substitution ($(x), `x`).
_TEXT, _QUOTED, _EXPANSION, _SUBSTITUTION = "text", "quoted", "expansion", "substitution"
_Part = Tuple[str, str]
#: A word (its parts) or an operator (its character), with where it starts in ``args``.
_WORD, _OP = "word", "op"
_Token = Tuple[str, Any, int]


def _plain(token: _Token) -> Optional[str]:
    """The text of a word that is one unquoted part, else None."""
    kind, parts, _ = token
    if kind == _WORD and len(parts) == 1 and parts[0][0] == _TEXT:
        return parts[0][1]
    return None


def _first_command(args: str) -> List[str]:
    """The arguments the CLI's bash parser makes of ``args``, as far as it was measured."""
    try:
        tokens = _lex(args)
    except _Unsupported:
        return []
    out: List[str] = []
    command = True  # nothing of the command yet: the next word is its name
    skipped = False  # a keyword was skipped, so a separator may follow it
    i = 0
    while i < len(tokens):
        kind, value, start = tokens[i]
        i += 1
        if kind == _OP:
            if command:
                if value == "\n" or value == "(" or (skipped and value in ";&"):
                    continue  # a blank line, a subshell, `for x; do`
                return []
            if value == "(":
                # Mid-command, a parenthesized group is dropped and the command goes on.
                depth = 1
                while i < len(tokens) and depth:
                    if tokens[i][0] == _OP:
                        depth += {"(": 1, ")": -1}.get(tokens[i][1], 0)
                    i += 1
                if depth:
                    break
                continue
            break
        parts = value
        plain = _plain(tokens[i - 1])
        if command:
            if plain in _SKIPPED_KEYWORDS:
                skipped = True
                continue
            if plain in _LOOP_KEYWORDS:
                if i + 1 < len(tokens) and _plain(tokens[i + 1]) == "in":
                    return []  # `for x in ...` with no `do`: no command
                skipped = True
                i += 1
                continue
            if plain in _NO_COMMAND:
                return []
            if plain in _DECLARATIONS:
                return [plain]
            if parts[0][0] == _TEXT and _ASSIGNMENT.match(parts[0][1]):
                continue
            if plain is not None and plain.startswith("["):
                # A test, `[ x ]` or `[x]`, skipped as far as its closing bracket.
                closing = plain
                while not closing.endswith("]"):
                    if i >= len(tokens) or tokens[i][0] != _WORD:
                        return []
                    closing = "".join(text for _, text in tokens[i][1])
                    i += 1
                continue
            if parts[0][0] == _SUBSTITUTION and parts[0][1].startswith("`"):
                # Measured, not explained: a command that starts with a backtick is one
                # word, the rest of ``args`` after that backtick.
                return [args[start + 1:]]
            command = False
            if any(k == _SUBSTITUTION for k, _ in parts) and len(parts) > 1:
                out.append("".join(text for _, text in parts))
            else:
                out.append("".join(_unquote(part) for part in parts))
            continue
        if any(k == _SUBSTITUTION for k, _ in parts):
            break
        if len(parts) == 1 and parts[0][0] == _EXPANSION:
            continue
        out.append("".join(_unquote(part) for part in parts))
    return out


def _unquote(part: _Part) -> str:
    """A word part as the parser's word list holds it: plain text without its backslashes,
    a string without its quotes when both are there, anything else as written."""
    kind, text = part
    if kind == _TEXT:
        return re.sub("\\\\([^\n\r  ])", r"\1", text)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


class _Unsupported(Exception):
    """An ``args`` this emulation does not follow the parser on."""


def _lex(src: str) -> List[_Token]:
    """``src`` as words and operators. A comment is dropped up to its line's end."""
    out: List[_Token] = []
    parts: List[_Part] = []
    text: List[str] = []
    start = 0
    i, n = 0, len(src)

    def begin() -> None:
        nonlocal start
        if not parts and not text:
            start = i

    def flush_text() -> None:
        if text:
            parts.append((_TEXT, "".join(text)))
            text.clear()

    def end_word() -> None:
        flush_text()
        if parts:
            out.append((_WORD, list(parts), start))
            parts.clear()

    while i < n:
        c = src[i]
        if c == "\\":
            if i + 1 >= n:  # a trailing backslash is dropped
                i += 1
                continue
            if src[i + 1] == "\n":  # a line continuation separates words
                end_word()
                i += 2
                continue
            begin()
            text.append(src[i:i + 2])
            i += 2
            continue
        if c in _BLANK:
            end_word()
            i += 1
            continue
        if c in _OPERATORS:
            if c in "<>" and not parts and text and "".join(text).isdigit():
                text.clear()  # `2>`: the digits are the redirection's, not a word
            end_word()
            out.append((_OP, c, i))
            i += 1
            continue
        if c == "#" and not parts and not text:
            j = src.find("\n", i)
            i = n if j == -1 else j
            continue
        begin()
        if c == "'":
            j = src.find("'", i + 1)
            j = n if j == -1 else j + 1
            flush_text()
            parts.append((_QUOTED, src[i:j]))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j = n if j >= n else j + 1
            flush_text()
            parts.append((_QUOTED, src[i:j]))
            i = j
            continue
        if c == "`":
            j = src.find("`", i + 1)
            if j == -1:  # an unclosed backtick is a plain character
                text.append(c)
                i += 1
                continue
            flush_text()
            parts.append((_SUBSTITUTION, src[i:j + 1]))
            i = j + 1
            continue
        if c == "$":
            j = _expansion_end(src, i)
            if j is None:
                lone = i + 1 >= n or src[i + 1] in _BLANK or src[i + 1] in _OPERATORS
                if lone and not parts and not text:  # a `$` by itself is no word
                    i += 1
                    continue
                text.append(c)
                i += 1
                continue
            flush_text()
            kind = (_SUBSTITUTION if src.startswith("$(", i) and not src.startswith("$((", i)
                    else _EXPANSION)
            parts.append((kind, src[i:j]))
            i = j
            continue
        text.append(c)
        i += 1
    end_word()
    return out


def _expansion_end(src: str, i: int) -> Optional[int]:
    """Where the expansion starting at ``src[i] == "$"`` ends, or None when it is no
    expansion (a ``$`` before a space, or before punctuation)."""
    n = len(src)
    if i + 1 >= n:
        return None
    c = src[i + 1]
    if c in "({":
        close = ")" if c == "(" else "}"
        depth, j = 0, i + 1
        while j < n:
            if src[j] == c:
                depth += 1
            elif src[j] == close:
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
        raise _Unsupported("unclosed expansion")
    if c in "'\"":
        j = src.find(c, i + 2)
        if j == -1:
            raise _Unsupported("unclosed quote")
        return j + 1
    if c.isascii() and (c.isalpha() or c == "_"):
        j = i + 2
        while j < n and src[j].isascii() and (src[j].isalnum() or src[j] == "_"):
            j += 1
        return j
    if c.isascii() and c.isdigit():
        return i + 2
    if c in "?$@*#-!":
        return i + 2
    return None
