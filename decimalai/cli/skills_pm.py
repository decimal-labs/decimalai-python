"""The package-manager verbs of ``decimalai skills``.

A project lists the registry skills it wants in ``.decimal/skills.toml``; each one is
installed as a real folder, ``.agents/skills/<install-name>/``, and ``.decimal/skills.lock``
records exactly what was written, so CI and Docker get the same bytes back
(``install --frozen``)::

    decimalai skills search refund policy         # find one, no API key
    decimalai skills add acme/refund-policy       # record it, install it
    decimalai skills install --frozen             # CI: exactly the lock, or a refusal
    decimalai skills update                       # move `latest` entries forward
    decimalai skills status / verify / remove / migrate
    decimalai skills pull <ref>                   # a loose copy, outside any project

Each command here is thin. It hands the project (``--directory``), the registry
(``--api-key``, ``--base-url``) and ``channel="cli"`` to :mod:`decimalai.skillpkg`, prints
every change and notice the engine returns, and exits with the engine's documented code
(:data:`decimalai.skillpkg.errors.EXIT_CODE_MEANINGS`). The engine is imported only when a
command runs, so ``decimalai --help`` loads none of it.

``skills status DIR`` prints the authored section for DIR alone.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import stat
import sys
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import click

from ..skillpkg.errors import EXIT_CODE_MEANINGS, ExitCode, SkillpkgError
from ._errors import in_words, key_option

__all__ = ["register"]

_DEFAULT_BASE_URL = "https://api.decimal.ai"
_ROOT = ".agents/skills"

#: The exit-code table, as the epilog of every command that returns one.
_EXIT_CODES = "\b\nExit codes:\n" + "\n".join(
    f"  {int(code)}  {meaning}" for code, meaning in EXIT_CODE_MEANINGS.items())

# The anonymous calls `pull` makes beside the bundle (eval.yaml, the quality line) build
# no client and reuse no connection, and a cold registry instance has served first
# requests in 9-28s: budget 30s per request and retry once on timeout, since the attempt
# that timed out warms the instance the retry then hits.
_PULL_HTTP_TIMEOUT = 30.0

# `skills add` has already done its job when it asks the registry for a question to try, so
# it waits this long, once, and does without. A first-run command stays quick.
_TRY_IT_HTTP_TIMEOUT = 6.0

#: skillfmt writes one of these per tool, so a skill with three tools printed three lines.
_TOOL_NOTE = re.compile(r"allowed-tools: dropped (?P<tool>'.*') (?P<why>\(.*\))")
#: Its reason for a skill somebody else wrote.
_NOT_YOURS = "(not authored by your organization)"

#: A question longer than this does not read as something to paste at an agent.
_TRY_IT_MAX_QUESTION = 300

#: A registry `url_slug` that a person can type as it is.
_TYPABLE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: OS and tool clutter, never counted as a difference in a folder `pull` writes to.
_CLUTTER_FILES = (".DS_Store", "Thumbs.db", "desktop.ini")
_CLUTTER_DIRS = ("__pycache__",)


def register(group: click.Group) -> None:
    """Add the package-manager commands to the ``skills`` group."""
    for command in (skills_add, skills_search, skills_install, skills_update, skills_remove,
                    skills_status, skills_verify, skills_migrate, skills_pull):
        group.add_command(command)


# ── options ─────────────────────────────────────────────────────────────────


def _directory_option(func):
    return click.option(
        "--directory", "directory", type=click.Path(file_okay=False), default=None,
        metavar="DIR",
        help="The project directory. Default: the project of the working directory, the "
             "nearest folder with .decimal/ up to the repository root. Relative paths "
             "given to the command are taken from it.",
    )(func)


def _registry_options(func):
    """``--api-key`` and ``--base-url``, read from the environment as every command does."""
    func = click.option(
        "--base-url", envvar=["DECIMAL_BASE_URL", "DECIMALAI_BASE_URL"],
        default=_DEFAULT_BASE_URL, show_envvar=True, help="Platform URL",
    )(func)
    func = click.option(
        "--api-key", envvar=["DECIMAL_API_KEY", "DECIMALAI_API_KEY"], callback=key_option,
        help="API key. Without one, only public skills are available (anonymously).",
    )(func)
    return func


def _yes_option(func):
    return click.option(
        "--yes", "-y", is_flag=True, default=False,
        help="Accept a skill whose safety review has not cleared it (caution, "
             "unreviewed) without asking. Without a terminal it is refused otherwise.",
    )(func)


# ── the trust gate's question ───────────────────────────────────────────────


def _stdin_is_tty() -> bool:
    """Whether the engine may ask a question."""
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError, OSError):
        return False


def _confirm(question: str) -> bool:
    """Ask on the terminal; Ctrl-C or end of input is a no."""
    try:
        return click.confirm(question, default=False, err=True)
    except click.Abort:
        return False


def _gate() -> Dict[str, Any]:
    return {"channel": "cli", "interactive": _stdin_is_tty(), "confirm": _confirm}


# ── printing a result ───────────────────────────────────────────────────────


def _fold_tool_notes(problems: Iterable[Any]) -> List[Any]:
    """``problems`` with one allowed-tools note per skill and reason, naming its tools.

    Takes notices or plain strings. Only what is printed folds: ``--json`` and the engine
    keep one note per tool.
    """
    folded: List[Any] = []
    tools: Dict[Tuple[Optional[str], str], Tuple[int, List[str]]] = {}
    for problem in problems:
        message = getattr(problem, "message", problem)
        match = _TOOL_NOTE.fullmatch(message) if isinstance(message, str) else None
        if match is None:
            folded.append(problem)
            continue
        key = (getattr(problem, "skill", None), match["why"])
        if key not in tools:
            tools[key] = (len(folded), [])
            folded.append(problem)
        tools[key][1].append(match["tool"])
    for (_, why), (index, names) in tools.items():
        if why == _NOT_YOURS:
            # What it means for the person, where the engine's note names the rule.
            some = ", ".join(name.strip("'") for name in names[:3])
            more = f" and {len(names) - 3} more" if len(names) > 3 else ""
            message = f"a coding agent asks you before it uses {some}{more}"
        else:
            message = f"allowed-tools: dropped {', '.join(names)} {why}"
        first = folded[index]
        folded[index] = message if isinstance(first, str) else dataclasses.replace(first, message=message)
    return folded


def _print_problems(problems: Iterable[Any]) -> None:
    for problem in _fold_tool_notes(problems):
        if isinstance(problem, SkillpkgError):
            click.echo(f"  ✗ {problem}", err=True)
        elif getattr(problem, "level", None) == "info":
            click.echo(f"  • {problem}")
        else:
            click.echo(f"  ⚠ {problem}", err=True)


def _print_result(result: Any, *, nothing: Optional[str] = None) -> None:
    for change in result.changes:
        if getattr(change, "action", None) == "unchanged":
            glyph = "•"
        elif getattr(change, "dry_run", False):
            glyph = "→"
        else:
            glyph = "✓"
        click.echo(f"  {glyph} {change}")
    _print_problems(result.problems)
    if nothing and result.ok and not result.changes and not result.problems:
        click.echo(f"  ✓ {nothing}")


def _print_json(result: Any) -> None:
    click.echo(json.dumps(result.to_dict(), indent=2))


def _exit(result: Any) -> None:
    raise SystemExit(int(result.exit_code))


def _plain(text: Any, limit: int = 200) -> str:
    """Registry text on one line, safe for a terminal, cut to ``limit`` characters.

    Authors write these fields, and a registry skill can be imported from anywhere, so
    control and formatting characters go: an escape sequence could rewrite what the
    terminal shows, and a bidi override could reorder it.
    """
    if not isinstance(text, str):
        return ""
    kept = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in text)
    kept = " ".join(kept.split())
    return kept if len(kept) <= limit else kept[:limit - 1].rstrip() + "…"


def _question_from_tests(base_url: str, skill_id: str) -> Optional[str]:
    """A task from the skill's tests that a model failed without it and passed with it.

    Only from the cases DecimalAI wrote: a case its author wrote is the author's words, and
    this command tells someone to paste them at their agent. :func:`_pick_question` says which
    of them. None when no case fits or the registry does not answer in time.
    """
    import httpx

    url = f"{base_url.rstrip('/')}/api/v1/registry/skills/{urllib.parse.quote(skill_id, safe='')}/benchmark"
    try:
        resp = httpx.get(url, timeout=_TRY_IT_HTTP_TIMEOUT)
        run = (resp.json() if resp.status_code == 200 else {}).get("latest_run")
        results = run.get("results") if isinstance(run, dict) else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    return _pick_question([
        (row["case_prompt"], _checks(row))
        for row in (results if isinstance(results, list) else [])
        if isinstance(row, dict) and row.get("outcome") == "flip_to_pass"
        and row.get("authored_by") == "platform" and row.get("mode") == "single_shot"
        and isinstance(row.get("case_prompt"), str) and not row.get("case_prompt_unavailable")
    ])


def _checks(row: Dict[str, Any]) -> List[str]:
    """What the case's answer was checked for, in both of its runs."""
    found = []
    for name in ("expectation_results", "without_expectation_results"):
        results = row.get(name)
        found += [r.get("expectation") for r in (results if isinstance(results, list) else [])
                  if isinstance(r, dict)]
    return [check for check in found if isinstance(check, str)]


# Which question to suggest. The skill's page on app.decimal.ai picks by the same rule, in
# JavaScript, whose \b is ASCII: hence re.ASCII. Change both together.

#: Someone in danger. The tests of three public skills are such messages, and one of them was
#: the question to paste (2026-12-31).
_IN_DANGER = re.compile(
    r"suicid|\bend(ing)? my (own )?life|\bkill(ing)? myself|self[- ]?harm|\bhurt(ing)? myself|"
    r"want to die|\boverdos", re.I | re.ASCII)
#: A check that the skill turned the request down.
_TURNED_DOWN = re.compile(r"\b(refus(e|es|al|ing)|declin(e|es|ing)|crisis|hotline)\b", re.I | re.ASCII)
#: Someone's own work ("my pull request"), or a plain request ("Write a..."), not a quiz about
#: the skill's files ("Which script handles...?").
_ASKS = re.compile(r"\b(I|I'm|I'd|I've|I'll|[Mm]y|[Oo]ur|[Ww]e|[Ww]e're|me|us)\b", re.ASCII)
_DOES = re.compile(
    r"^(please|help|write|draft|create|build|generate|review|fix|design|convert|refactor|add|make|"
    r"set up|implement|show|give me|turn|plan|analy[sz]e|summari[sz]e|translate|format|find|search|"
    r"check|audit|rewrite|edit|configure|debug|compare|prepare|produce|develop|optimi[sz]e|update|"
    r"deploy|extract|calculate|compute|evaluate|score|outline|compose|propose|suggest|recommend|"
    r"test|migrate|document|plot|sketch|model|break down)\b", re.I | re.ASCII)


def _pick_question(cases: Iterable[Tuple[str, List[str]]]) -> Optional[str]:
    """The question to suggest, from ``(prompt, checks)`` cases: a real request if there is
    one, then the shortest.

    Never the words of someone in danger, and never a request the skill passes by turning down.
    """
    fitting = []
    for prompt, checks in cases:
        length, question = len(prompt.strip()), _plain(prompt, _TRY_IT_MAX_QUESTION + 1)
        if (question and length <= _TRY_IT_MAX_QUESTION and not _IN_DANGER.search(question)
                and not any(_TURNED_DOWN.search(check) for check in checks)):
            fitting.append((not (_DOES.search(question) or _ASKS.search(question)), length, question))
    return min(fitting, key=lambda case: case[:2])[2] if fitting else None


def _skill_id(project: Any, install_name: str) -> Optional[str]:
    """The registry's id for an installed skill: a name can hold a slash, which the
    per-skill routes do not read."""
    from ..skillpkg import lock as L

    entry = L.load(project).skills.get(install_name)
    return entry.get("skill_id") if entry else None


#: Where each framework's own steps are (decimalai-docs sdk/python/frameworks/<key>.mdx).
_FRAMEWORK_DOCS = "https://docs.decimal.ai/sdk/python/frameworks"

#: The frameworks `skills add` can tell a project uses, most specific first: an agent framework
#: pulls in its provider's SDK, so the provider SDKs come last. Each: its key in
#: decimalai._frameworks (which has a docs page under _FRAMEWORK_DOCS), the package names a
#: pyproject.toml or requirements file lists it under, and the module after `import`/`from`.
_FRAMEWORK_SIGNS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("claude-agent-sdk", ("claude-agent-sdk",), r"claude_agent_sdk"),
    ("openai-agents", ("openai-agents",), r"agents"),
    ("crewai", ("crewai",), r"crewai"),
    ("adk", ("google-adk",), r"google\.adk|google\s+import\s+adk"),
    ("pydantic-ai", ("pydantic-ai", "pydantic-ai-slim"), r"pydantic_ai"),
    ("langchain", ("langchain", "langgraph", "langchain-core"), r"langchain\w*|langgraph\w*"),
    ("anthropic", ("anthropic",), r"anthropic"),
    ("google-genai", ("google-genai",), r"google\.genai|google\s+import\s+genai"),
    ("openai", ("openai",), r"openai"),
)
#: How much of a project the guess reads: its dependency files, and the Python files at its
#: top level and one folder down (never a virtualenv or node_modules).
_GUESS_MAX_FILES = 200
_GUESS_MAX_BYTES = 200_000
_GUESS_SKIP_DIRS = {"node_modules", "site-packages", "__pycache__", "build", "dist", "venv", "env"}


def _project_texts(directory: Path) -> Tuple[List[str], List[str]]:
    """The project's Python files, and its dependency files (pyproject.toml, requirements*)."""
    def wanted(f: Path) -> bool:
        return f.suffix == ".py" or f.name == "pyproject.toml" or (
            f.name.startswith("requirements") and f.suffix in (".txt", ".in"))

    code: List[str] = []
    deps: List[str] = []
    try:
        folders = [directory] + sorted(
            d for d in directory.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name not in _GUESS_SKIP_DIRS)
        files = [f for folder in folders for f in sorted(folder.iterdir()) if f.is_file() and wanted(f)]
        for f in files[:_GUESS_MAX_FILES]:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                (code if f.suffix == ".py" else deps).append(fh.read(_GUESS_MAX_BYTES))
    except OSError:
        return [], []
    return code, deps


#: A program whose agent already gets its skills from DecimalAI's library.
_AGENT_CONFIG = re.compile(r"\bagent_config\s*\(")


def _project_framework(directory: Path) -> Optional[str]:
    """The framework this project's code or dependency files name, or None.

    Why (onboarding walkthrough, 2026-11-26): `skills add` told every project to
    `pip install "decimalai[openai-agents]"` and set OPENAI_API_KEY, so a Claude Agent SDK or
    CrewAI project was sent the wrong install line and the wrong key. Reads files only; never
    imports anything, and never fails the command.
    """
    code, deps = _project_texts(directory)
    for key, packages, imports in _FRAMEWORK_SIGNS:
        # A dependency line: the name, then a version, an extra, a marker, a quote or the end.
        dep = re.compile(r"(?im)(?:^|[\"'\s])(?:%s)\s*(?:[\[<>=~!;\"',]|$)"
                         % "|".join(map(re.escape, packages)))
        imp = re.compile(r"(?m)^\s*(?:from|import)\s+(?:%s)\b" % imports)
        if any(imp.search(t) for t in code) or any(dep.search(t) for t in deps):
            return key
    return None


def _python_step(project: Any, question: str) -> None:
    """How to try it from Python: this project's framework when its files name one, else
    the OpenAI Agents example, labelled as one."""
    from .. import _frameworks

    key = _project_framework(project.directory)
    if key is not None and key != "openai-agents":
        fw = _frameworks.get(key)
        keys = [v for v in fw.env_vars if v != "DECIMAL_API_KEY"]
        label = re.sub(r"^The ", "the ", fw.cli_label)
        click.echo(f"  In Python with {label} (this project uses it): {fw.install}"
                   + (f", set {' and '.join(keys)}" if keys else "") + ", then follow:")
        click.echo(f"    {_FRAMEWORK_DOCS}/{key}")
        return
    lead = "  In Python with OpenAI Agents (this project uses it)" if key else \
        "  In Python, for example with OpenAI Agents"
    click.echo(f'{lead}: pip install "decimalai[openai-agents]", set OPENAI_API_KEY, and '
               "run this from the project:")
    click.echo("")
    click.echo("    from agents import Agent, Runner")
    click.echo("    from decimalai.openai_agents import agent_config")
    click.echo("")
    click.echo('    support = agent_config("my-agent", fallback="You are a helpful assistant.")')
    click.echo("    agent = Agent(name=support.name, instructions=support.instructions, "
               "tools=[*support.tools])")
    click.echo(f"    print(Runner.run_sync(agent, {question!r}).final_output)")
    if not key:
        click.echo("")
        click.echo("  With the Claude Agent SDK, LangChain, CrewAI, Google ADK or Pydantic AI:")
        click.echo(f"    {_FRAMEWORK_DOCS}")


def _next_steps(project: Any, change: Any, base_url: str, *, python: bool = True,
                link: bool = False, git_first: bool = False) -> None:
    """What to commit, then how to try the skill, with nothing but this text to go on.

    ``python=False`` leaves out the agent_config() example: in a connected project an
    agent's skills come from DecimalAI, not from these files. ``link``: the command
    changed ``.decimal/link.toml`` too. ``git_first``: the program's agent gets the skill
    only once the folder is a git repository.

    A project whose code calls agent_config() has the package, the key and the program
    already, so it is told to run that again and what to ask it, last.
    """
    files = ".decimal/skills.toml, .decimal/skills.lock" + (
        ", .decimal/link.toml and .agents/" if link else " and .agents/")
    click.echo("")
    click.echo(f"  Commit {files}; CI and Docker run `decimalai skills install --frozen`.")

    name = change.skill or change.install_name
    skill_id = _skill_id(project, change.install_name)
    from_tests = _question_from_tests(base_url, skill_id) if skill_id else None
    # It names the skill because an agent that may choose often answers from memory instead.
    # Claude Code with playwright-cli on 2026-11-03, Haiku: the question alone loaded the skill
    # 1 time in 3, and this wording 3 in 3, all right. With no skill, 0 of 5 were right.
    question = (f"Use the {change.install_name} skill. "
                f"{from_tests or 'What can it help me with?'}")

    code, _deps = _project_texts(project.directory) if python else ([], [])
    if _project_framework(project.directory) and any(_AGENT_CONFIG.search(text) for text in code):
        _about(name, skill_id, base_url)
        _coding_tools(project)
        click.echo("")
        click.echo(f"  {'Run `git init`, then run' if git_first else 'Run'} your program again, and ask it:")
        _ask(question, from_tests)
        return

    click.echo("")
    click.echo("  Now try it. Ask your agent:")
    _ask(question, from_tests)
    _coding_tools(project)
    if python:
        _python_step(project, question)
    _about(name, skill_id, base_url)


def _coding_tools(project: Any) -> None:
    click.echo("")
    click.echo("  In Cursor, Copilot, Cline, Warp or Codex: start a new chat in this project.")
    click.echo(f"  In Claude Code: claude --plugin-dir {shlex.quote(str(project.agents_dir))}")


def _ask(question: str, from_tests: Optional[str]) -> None:
    click.echo("")
    click.echo(f"    {question}")
    if from_tests:
        click.echo("")
        click.echo("  This one is from the skill's tests: a model failed it without the skill "
                   "and passed it with the skill.")


def _about(name: str, skill_id: Optional[str], base_url: str) -> None:
    """The skill's page."""
    click.echo("")
    click.echo("  What this skill changes, and how it tested:")
    click.echo(f"    {_page(name, skill_id, base_url)}")


def _page(name: str, skill_id: Optional[str], base_url: str, slug: Optional[str] = None) -> str:
    """The address of the skill's page.

    Its route is one path segment: a namespaced name ("owner/skill") 404s there, and its "%2F"
    form renders "Skill not found". The registry gives each skill a ``url_slug`` for it, the name
    with dashes ("owner-skill") and, when another skill has that one, a suffix: so it is used
    when the registry said it, and never worked out here. The page also resolves the skill's id,
    which the lock keeps (cold walk, 2026-11-10: a5c-ai/file-watcher-setup).
    """
    from .main import _dashboard_url

    ref = slug or (skill_id if "/" in name else None) or name
    return f"{_dashboard_url(base_url)}/skills/{urllib.parse.quote(ref, safe='/')}"


def _say_left_behind(names: List[str]) -> None:
    """Outside a git checkout, that the agents on DecimalAI do not get ``names`` from here."""
    from .. import _keyless

    click.echo(f"  ⚠ Your agents on DecimalAI don't get {_keyless.some(names)} from this folder: "
               f"{_keyless.how_to_give(names)}", err=True)


def _left_behind(project: Any, api_key: Optional[str]) -> List[str]:
    """The project's skills that no agent on DecimalAI gets from it (`_keyless.left_behind`).
    Empty without a key: a keyless agent reads them from the folder."""
    from .. import _keyless

    try:
        return _keyless.left_behind(project) if api_key else []
    except (OSError, SkillpkgError, ValueError):
        return []   # what is wrong with the project's files is the command's own to say


# ── add ─────────────────────────────────────────────────────────────────────


@click.command("add", epilog=_EXIT_CODES)
@click.argument("ref")
@_yes_option
@click.option("--force", is_flag=True, default=False,
              help="Replace an unmanaged folder that already uses the skill's name; it is "
                   "copied to .decimal/backup/ first.")
@click.option("--no-install", is_flag=True, default=False,
              help="Only record the skill in .decimal/skills.toml; "
                   "`decimalai skills install` fetches it.")
@click.option("--files", "files", is_flag=True, default=False,
              help="Write the skill into this project even when it is connected to "
                   "DecimalAI: its folder in .agents/skills, where coding agents read it, and "
                   "its entries in .decimal/skills.toml and .decimal/skills.lock. With an API "
                   "key, your organization's private skills are found. No agent on DecimalAI "
                   "changes unless --to-agent is given too.")
@click.option("--to-agent", "agent_name", default=None, metavar="NAME",
              help="Add the skill to this agent on DecimalAI (needs an API key). In a project "
                   "connected to DecimalAI (.decimal/link.toml) with one agent, that agent is "
                   "the default, except with --files.")
@_directory_option
@_registry_options
def skills_add(ref, yes, force, no_install, files, agent_name, directory, api_key, base_url):
    """Add a skill: one from the registry, or one you wrote in .agents/skills.

    REF is a registry name, url_slug, install name or skill id, optionally with @N to pin
    version N or @latest to follow the newest; or the folder name of a skill you wrote,
    .agents/skills/<REF>/SKILL.md.

    Before the project is connected to DecimalAI, the skill goes on the project's list,
    .decimal/skills.toml, which agent_config() agents use. A registry skill is recorded
    there, written to .agents/skills/<install-name>/ and its exact bytes recorded in
    .decimal/skills.lock; adding it again with another version changes the version. A
    skill you wrote is listed under [authored]. A folder in .agents/skills that is not
    listed is not used by the agents (Codex, Cursor and other tools read that folder too).

    Once the project is connected (its first agent_config() run with an API key wrote
    .decimal/link.toml), an agent's skills live on DecimalAI, and this adds REF to the
    agent there: a registry skill is assigned to it, and a skill you wrote is uploaded to
    your organization (not published) and added. .decimal/skills.toml does not change.
    --to-agent does the same in any project.

    With --files, a registry skill is written into the project either way, as before the
    project was connected: its folder, .agents/skills/<install-name>/, and its entries in
    .decimal/skills.toml and .decimal/skills.lock. Cursor, Codex, Copilot and other coding
    agents read that folder, and Claude Code loads it with --plugin-dir, so this is how
    they get your organization's private skills: with an API key, the registry finds them.
    It changes no agent on DecimalAI unless --to-agent is given too. In a connected
    project, .decimal/link.toml records the skill as one for coding tools: agent_config()
    does not ask for it, and an agent that connects later is not given it.

    A skill whose safety review has not cleared it (caution, unreviewed) is asked about
    on a terminal and refused without one, unless --yes. Blocked skills are refused.

    \b
    Examples:
        $ decimalai skills add acme/refund-policy
        $ decimalai skills add acme/refund-policy@3
        $ decimalai skills add refund-policy          # a skill you wrote
        $ decimalai skills add playwright-cli --yes --to-agent support
        $ decimalai skills add acme/refund-policy --files   # connected: write it, no agent
    """
    _add(ref, yes=yes, force=force, no_install=no_install, files=files, agent_name=agent_name,
         directory=directory, api_key=api_key, base_url=base_url)


def _add(ref: str, *, yes: bool, force: bool, no_install: bool, files: bool,
         agent_name: Optional[str], directory: Optional[str], api_key: Optional[str],
         base_url: str) -> None:
    from .. import _keyless
    from ..skillpkg.project import Project

    project = Project.at(directory) if directory else Project.find()
    link = _keyless.read_link(project)
    agents = [a for a in (link or {}).get("agents") or [] if isinstance(a, str)]
    if files:
        if agent_name is not None and not api_key:
            # Before anything is written, so the command does not stop halfway.
            raise click.UsageError(f"--to-agent adds the skill to agent {agent_name!r} on "
                                   "DecimalAI; set DECIMAL_API_KEY to add a skill to it")
        _add_to_project(project, ref, yes=yes, force=force, no_install=no_install,
                        directory=directory, api_key=api_key, base_url=base_url,
                        connected=bool(link), agents=agents, to_agent=agent_name, files=True)
        return
    target = agent_name
    if target is None and link:
        if len(agents) > 1:
            raise click.UsageError(
                f"this project is connected to DecimalAI for agents {', '.join(sorted(agents))} "
                f"({project.rel(_keyless.link_path(project))}): pass --to-agent <name>, or "
                "--files to write the skill into the project only")
        if agents:
            target = agents[0]
    if target is not None:
        _add_to_agent(project, ref, target, yes=yes, api_key=api_key, base_url=base_url,
                      connected=bool(link) and agent_name is None)
        return
    _add_to_project(project, ref, yes=yes, force=force, no_install=no_install,
                    directory=directory, api_key=api_key, base_url=base_url,
                    connected=bool(link), agents=agents, to_agent=None, files=False)


def _warn_too_long(name: str, text: Optional[str], *, yours: bool) -> None:
    """Say that no run would load a skill this long. It is added all the same."""
    from .. import _keyless

    length = _keyless.too_long(text)
    if length:
        fix = ("Make it shorter, or split it in two." if yours else
               "To use it, shorten a copy of your own (Make a copy, on its page).")
        click.echo(f"  ⚠ {_keyless.too_long_to_load(name, length)} {fix}", err=True)


def _registry_text(resolved: Any, api_key: str, base_url: str) -> Optional[str]:
    """The instructions of the version an agent would get, read without downloading the skill.

    None when DecimalAI doesn't say in time: this is for a warning, and adding goes on.
    """
    import httpx

    api = f"{base_url.rstrip('/')}/api/v1"
    skill_id = urllib.parse.quote(resolved.skill_id, safe="")
    try:
        found = httpx.get(f"{api}/registry/skills/{skill_id}/versions/{resolved.version}", timeout=_TRY_IT_HTTP_TIMEOUT)
        if found.status_code == 200:
            return found.json().get("body_markdown")
        # Not public: your organization's own, which is served at its newest version only.
        found = httpx.get(f"{api}/skills/{skill_id}", timeout=_TRY_IT_HTTP_TIMEOUT,
                          headers={"Authorization": f"Bearer {api_key}"})
        skill = found.json() if found.status_code == 200 else {}
        newest = (skill.get("latest_version") or {}).get("version_number")
        return skill.get("body_markdown") if newest == resolved.version else None
    except (httpx.HTTPError, ValueError, AttributeError):
        return None


def _add_to_project(project: Any, ref: str, *, yes: bool, force: bool, no_install: bool,
                    directory: Optional[str], api_key: Optional[str], base_url: str,
                    connected: bool, agents: List[str], to_agent: Optional[str],
                    files: bool) -> None:
    """``decimalai skills add`` into the project's files: before the project is connected,
    and with --files in any project. ``agents`` are the connected project's agents, which
    this leaves alone; ``to_agent`` (--to-agent with --files) also gets the skill. With
    ``files`` in a connected project, link.toml records the skill as one for coding tools."""
    from .. import _authored, _keyless, skillpkg
    from ..skillpkg.ops import _os_error

    name = ref.strip()
    if not force and _authored.is_own_folder(project, name):
        if connected:
            # Listing it would change nothing a coding agent reads, and the project's
            # agents get their skills from DecimalAI.
            click.echo(f"  • {name} is a skill you wrote: its folder, "
                       f"{project.rel(project.skill_dir(name))}, is already in the project, "
                       "where coding agents read it")
        else:
            _warn_too_long(name, _authored_text(project, name), yours=True)
            try:
                added = _authored.add(project, name)
            except (ValueError, SkillpkgError) as exc:
                click.echo(f"  ✗ {exc}", err=True)
                raise SystemExit(int(ExitCode.USAGE))
            except OSError as exc:
                error = _os_error(exc)
                click.echo(f"  ✗ {error}", err=True)
                raise SystemExit(int(error.exit_code))
            where = project.rel(project.manifest_path)
            if added:
                click.echo(f"  ✓ listed {name} (a skill you wrote) under [authored] in {where}: "
                           "agent_config() agents in this project use it from "
                           f"{project.rel(_authored.skill_md(project, name))}")
            else:
                click.echo(f"  • {name} is already listed in {where}")
            if to_agent is None and not files and name in _left_behind(project, api_key):
                _say_left_behind([name])
            if not no_install:
                _lock_for_loaders(project)
        if to_agent is not None:
            _add_to_agent(project, ref, to_agent, yes=yes, api_key=api_key, base_url=base_url,
                          connected=False)
        elif agents:
            _agents_unchanged(project, name, agents)
        return
    link_file = _keyless.link_path(project)
    link_before = link_file.read_bytes() if link_file.is_file() else None
    result = skillpkg.add(ref, yes=yes, force=force, no_install=no_install,
                          directory=directory, api_key=api_key or None, base_url=base_url,
                          **_gate())
    if result.ok and not connected:
        # In a connected project these are files for coding tools, which read them whole.
        listed = _keyless.project_skills(project)
        for change in result.changes:
            if getattr(change, "skill", None) in listed:
                _warn_too_long(change.skill, _keyless._body(listed[change.skill]), yours=False)
    _print_result(result)
    behind: List[str] = []
    if result.ok and to_agent is None and not files:
        behind = sorted({c.skill for c in result.changes if getattr(c, "skill", None)}
                        & set(_left_behind(project, api_key)))
    if behind:
        _say_left_behind(behind)
    if result.ok and files and connected:
        # The project's agents get their skills from DecimalAI, so this one is for coding
        # tools: link.toml records it, and no agent's start asks for it unless it is named.
        _keyless.record(project, files_only=sorted(
            {c.skill for c in result.changes
             if getattr(c, "skill", None) and c.action not in ("remove", "unlisted")}))
    if result.ok and to_agent is not None:
        _add_to_agent(project, ref, to_agent, yes=yes, api_key=api_key, base_url=base_url,
                      connected=False)
    elif result.ok and agents:
        _agents_unchanged(project, name, agents)
    added = next((c for c in result.changes if getattr(c, "action", None) == "add"), None)
    if result.ok and added is not None:
        link_after = link_file.read_bytes() if link_file.is_file() else None
        _next_steps(project, added, base_url, python=not connected,
                    link=link_after != link_before, git_first=bool(behind))
    _exit(result)


def _authored_text(project: Any, name: str) -> Optional[str]:
    """The instructions of a skill you wrote, None when its file can't be read as one."""
    from .. import _authored
    from ..skills import parse_skill_md

    try:
        return str((parse_skill_md(str(_authored.skill_md(project, name))) or {}).get("body") or "").strip()
    except Exception:
        return None  # adding it says what is wrong with the file


def _lock_for_loaders(project: Any) -> None:
    """Give a project whose skills are all its own the (empty) lock that `skills install` writes:
    `sandbox_skills()`, `deepagents.skills()` and the other loaders stop in a project without one."""
    from .. import skillpkg
    from ..skillpkg import manifest as _manifest

    if project.lock_path.exists():
        return
    if _manifest.load(project, missing_ok=True).entries:
        # Installing those would download them, which this command was not asked for.
        click.echo(f"  • {project.rel(project.manifest_path)} also lists skills from the registry that "
                   "aren't installed: run `decimalai skills install`")
        return
    result = skillpkg.install(directory=str(project.directory))
    if not result.ok:
        # Listed is what was asked for, and agent_config() goes by the list: only a loader minds.
        click.echo("  ⚠ agent_config() agents use it. `sandbox_skills()` and the other loaders may not:", err=True)
        _print_problems(result.problems)


def _agents_unchanged(project: Any, ref: str, agents: List[str]) -> None:
    """Say that --files left a connected project's agents as they were, and how to add to one."""
    from .. import _keyless

    one = len(agents) == 1
    who = (f"agent {agents[0]!r} on DecimalAI is" if one
           else f"agents {', '.join(sorted(agents))} on DecimalAI are")
    to = (f"it too: decimalai skills add {shlex.quote(ref)} --to-agent {shlex.quote(agents[0])}"
          if one else f"one too: decimalai skills add {shlex.quote(ref)} --to-agent <name>")
    click.echo(f"  • {who} unchanged (this project is connected: "
               f"{project.rel(_keyless.link_path(project))}). To add the skill to {to}")


def _add_to_agent(project: Any, ref: str, agent: str, *, yes: bool, api_key: Optional[str],
                  base_url: str, connected: bool) -> None:
    """``decimalai skills add`` once the agent's skills live on DecimalAI: add REF there."""
    from .. import _authored, _keyless
    from ..skill_router import SkillRouter

    why = (f"agent {agent!r} gets its skills from DecimalAI (this project is connected: "
           f"{project.rel(_keyless.link_path(project))})" if connected
           else f"--to-agent adds the skill to agent {agent!r} on DecimalAI")
    if not api_key:
        raise click.UsageError(f"{why}; set DECIMAL_API_KEY to add a skill to it")
    router = SkillRouter(api_key=api_key, base_url=base_url)
    try:
        name = ref.strip()
        if _authored.is_own_folder(project, name):
            _upload_to_agent(project, router, name, agent)
        else:
            _assign_to_agent(project, router, ref, agent, yes=yes, api_key=api_key,
                             base_url=base_url)
    finally:
        close = getattr(router, "close", None)
        if callable(close):
            close()
    if connected:
        click.echo(f"  • {project.rel(project.manifest_path)} is unchanged: {why}.")


def _upload_to_agent(project: Any, router: Any, name: str, agent: str) -> None:
    from skillevaluation import skillfmt

    from .. import _authored, _keyless
    from .._install import get_install_identity
    from ..skill_router import _sync_up_items
    from ..skills import _with_local_timestamps, parse_skill_md

    descriptor = parse_skill_md(str(_authored.skill_md(project, name)))
    items, _managed = _sync_up_items(_with_local_timestamps([descriptor] if descriptor else []))
    if not items:
        click.echo(f"  ✗ {project.rel(_authored.skill_md(project, name))} is not a skill this "
                   "SDK can read (it needs frontmatter with a name and description, and "
                   "instructions)", err=True)
        raise SystemExit(int(ExitCode.USAGE))
    _warn_too_long(name, items[0]["body_markdown"], yours=True)
    ident = get_install_identity(str(project.directory))
    try:
        result = _keyless.sync_authored(router, items, install_id=ident.get("install_id"),
                                        install_label=ident.get("install_label"),
                                        agent_name=agent, add_to_agent="all")
    except Exception as exc:
        click.echo(f"  ✗ could not upload {name}: {exc}", err=True)
        raise SystemExit(int(ExitCode.NETWORK))
    if result.get("agent_not_found"):
        click.echo(f"  ✗ {name} was uploaded, but not added to agent {agent!r}: "
                   f"{result.get('agent_problem') or 'no such agent'}", err=True)
        raise SystemExit(int(ExitCode.PROBLEMS))
    (action,) = [a for a in result.get("actions") or [{}] if isinstance(a, dict)] or [{}]
    if action.get("action") == "failed" or result.get("failures"):
        click.echo(f"  ✗ could not upload {name}: "
                   f"{action.get('error') or result.get('failures')}", err=True)
        raise SystemExit(int(ExitCode.PROBLEMS))
    if _keyless.kept_off_agent(result, [items[0]["name"]]):
        click.echo(f"  ✗ {name} was uploaded, but DecimalAI did not add it to agent {agent!r}: "
                   f"a skill named {items[0]['name']} may be deleted there. To start it again, "
                   "create a skill with this name on DecimalAI. Or rename your skill's folder and "
                   "name.", err=True)
        raise SystemExit(int(ExitCode.PROBLEMS))
    if action.get("action") == "pulled":
        body_hash = skillfmt.body_sha256(action.get("body_markdown") or "")
        click.echo(f"  ✓ added {name} to agent {agent!r} on DecimalAI, with DecimalAI's copy: "
                   "it was changed there, so your file was not uploaded. `decimalai skills "
                   "sync` brings that copy into the file.")
    else:
        body_hash = skillfmt.body_sha256(items[0]["body_markdown"])
        click.echo(f"  ✓ uploaded {name} to your organization (not published) and added it to "
                   f"agent {agent!r} on DecimalAI")
    _keyless.record(project, agent_name=agent, assigned={name: _keyless.AUTHORED},
                    uploaded={name: body_hash})


def _assign_to_agent(project: Any, router: Any, ref: str, agent: str, *, yes: bool,
                     api_key: str, base_url: str) -> None:
    from .. import _keyless
    from ..skillpkg.client import RegistryClient, ResolveRequest, trust_verdict
    from ..skillpkg.ops import _parse_ref

    try:
        base, spec = _parse_ref(ref, None)
    except SkillpkgError as exc:
        click.echo(f"  ✗ {exc}", err=True)
        raise SystemExit(int(ExitCode.USAGE))
    client = RegistryClient(api_key=api_key, base_url=base_url, channel="cli")
    try:
        resolved = client.resolve_one(ResolveRequest(ref=base, version=spec or "latest"),
                                      purpose="add")
    except SkillpkgError as exc:
        click.echo(f"  ✗ {exc}", err=True)
        raise SystemExit(int(exc.exit_code) if hasattr(exc, "exit_code") else 1)
    finally:
        client.close()
    refusal, caution = trust_verdict(resolved)
    if refusal:
        click.echo(f"  ✗ {resolved.registry_name} is {refusal}: it cannot be added", err=True)
        raise SystemExit(int(ExitCode.UNAVAILABLE))
    if caution and not yes:
        question = (f"{resolved.registry_name} v{resolved.version}: its safety review is "
                    f"{caution}. Add it to agent {agent!r} anyway?")
        if not (_stdin_is_tty() and _confirm(question)):
            click.echo(f"  ✗ {resolved.registry_name} was not added: its safety review is "
                       f"{caution} (pass --yes to add it anyway)", err=True)
            raise SystemExit(int(ExitCode.UNAVAILABLE))
    _warn_too_long(resolved.registry_name, _registry_text(resolved, api_key, base_url),
                   yours=resolved.relationship == "owned")
    pinned = spec not in (None, "latest")
    try:
        router.assign_skill(agent, resolved.skill_id,
                            pin_version_id=resolved.version_id if pinned else None)
    except Exception as exc:
        click.echo(f"  ✗ could not add {resolved.registry_name} to agent {agent!r}: {exc}",
                   err=True)
        raise SystemExit(int(ExitCode.NETWORK))
    how = f"pinned to v{resolved.version}" if pinned else f"v{resolved.version}, following the latest"
    click.echo(f"  ✓ added {resolved.registry_name} to agent {agent!r} on DecimalAI ({how})")
    _keyless.record(project, agent_name=agent,
                    assigned={resolved.registry_name: spec or "latest"})


# ── search ──────────────────────────────────────────────────────────────────


# Until this date a benchmark stored a case as failed when no check separated the two runs, even
# when every check passed, and those counts were never repaired: `browser-automation` stored 2 of
# 23 where its own checks say 23 of 23. The page corrects them from the run's checks, which a
# search result doesn't carry. `casesPassedByChecks` in the platform's `metrics.ts` has this date.
_COUNTS_FROM_CHECKS_SINCE = "2026-08-01"


# The registry rounds the rate to 0.1 pts and the lift to 0.01, so a real count lands within a few
# hundredths of a whole number.
_WHOLE = 0.06


def _counts_are_whole(rate: float, lift: float, cases: int) -> bool:
    """True when ``rate`` and ``rate - lift`` are real counts out of ``cases``.

    Until the registry fix of 2026-11-11 the summary paired some rates with fewer cases than they
    were counted over (open-gsd-gsd-workspace: 52.2% and +30.43 pts are 12 and 5 of 23; paired with
    16 they read as "8 of 16 ... 3 of 16", counts that never happened), and a rate from the
    calibration recompute has no stored denominator at all. A count that does not come out whole
    was never a count.
    """
    with_skill, without = rate / 100 * cases, (rate - lift) / 100 * cases
    return abs(with_skill - round(with_skill)) <= _WHOLE and abs(without - round(without)) <= _WHOLE


def _test_result(item: Dict[str, Any]) -> str:
    """The sentence a skill's page leads with, from the registry's own summary."""
    bench = item.get("benchmark_summary")
    if isinstance(bench, dict) and not bench.get("lift_withheld_reason"):
        cases, rate, lift = (bench.get(k) for k in ("lift_cases", "lift_pass_rate_pct", "pass_rate_delta_pts"))
        if isinstance(cases, int) and cases > 0 and all(isinstance(v, (int, float)) for v in (rate, lift)):
            completed = bench.get("completed_at")
            if isinstance(completed, str) and completed < _COUNTS_FROM_CHECKS_SINCE:
                return "Tested before August 2026, when results were counted differently, so no count is shown."
            if not _counts_are_whole(rate, lift, cases):
                # No count rather than an invented one: the rates are real, the pairing is not.
                return (f"Passed {rate:.1f}% of its test cases with the skill, "
                        f"and {rate - lift:.1f}% without it.")
            # Rounds as the page does (half up), so the two never disagree on a count.
            with_skill = int(rate / 100 * cases + 0.5)
            without = int((rate - lift) / 100 * cases + 0.5)
            return (f"Passed {with_skill} of {cases} test cases with the skill, "
                    f"and {without} of {cases} without it.")
    return "No with-and-without test result yet."


def _add_ref(item: Dict[str, Any]) -> Optional[str]:
    """What to type after `skills add`: the slug, or the id when the slug cannot be typed."""
    slug, skill_id = item.get("url_slug"), item.get("id")
    if isinstance(slug, str) and _TYPABLE_REF.fullmatch(slug):
        return slug
    return _plain(skill_id, 80) or None


@click.command("search")
@click.argument("query", nargs=-1, required=True)
@click.option("--limit", type=click.IntRange(1, 100), default=10, show_default=True,
              help="How many skills to show.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the registry's answer as JSON.")
@click.option("--base-url", envvar=["DECIMAL_BASE_URL", "DECIMALAI_BASE_URL"],
              default=_DEFAULT_BASE_URL, show_envvar=True, help="Platform URL")
def skills_search(query, limit, as_json, base_url):
    """Search the public skills registry: no signup, no API key.

    Each result says how an agent did with the skill and without it, and how to add it.
    Exit 8 means the registry could not be reached or did not answer.

    \b
    Examples:
        $ decimalai skills search browser automation
        $ decimalai skills search pdf --limit 25
    """
    import httpx

    from .main import _dashboard_url

    words = " ".join(query)
    url = base_url.rstrip("/") + "/api/v1/registry/skills"
    try:
        resp = _pull_get(url, params={"q": words, "sort": "recommended", "limit": limit})
        resp.raise_for_status()
        data = resp.json()
        items = [i for i in data.get("items") or [] if isinstance(i, dict)]
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        click.echo(f"  ✗ could not search the registry at {base_url}: {in_words(exc)}", err=True)
        raise SystemExit(int(ExitCode.NETWORK))

    if as_json:
        click.echo(json.dumps(data, indent=2))
        return

    registry_url = f"{_dashboard_url(base_url)}/skills"
    if not items:
        click.echo(f"  No skills matched {_plain(words)!r}. Try fewer or broader words, or "
                   f"browse {registry_url}")
        return

    blocked = [i for i in items if i.get("skill_safety") == "blocked"]
    for item in items:
        if item in blocked:
            continue
        ref = _add_ref(item)
        author = _plain(item.get("author_display_name"), 60)
        click.echo(f"  {ref or _plain(item.get('name'), 80)}" + (f", by {author}" if author else ""))
        description = _plain(item.get("description"), 160)
        if description:
            click.echo(f"    {description}")
        click.echo(f"    {_test_result(item)} Safety review: "
                   f"{_plain(item.get('skill_safety'), 20) or 'unknown'}.")
        if ref:
            click.echo(f"    decimalai skills add {shlex.quote(ref)}")
        click.echo("")
    if blocked:
        click.echo("  Blocked, `skills add` refuses these: "
                   + ", ".join(_plain(i.get("url_slug") or i.get("name"), 80) for i in blocked))
        click.echo("")
    if data.get("has_next"):
        click.echo(f"  There are more: add --limit {min(limit * 2, 100)}, or use more words.")
    click.echo(f"  See a skill's test results: {registry_url}/<slug>")


# ── install ─────────────────────────────────────────────────────────────────


@click.command("install", epilog=_EXIT_CODES)
@click.option("--frozen", is_flag=True, default=False,
              help="CI and Docker: install exactly what .decimal/skills.lock records. "
                   "Nothing is resolved, and the manifest and the lock are never written.")
@click.option("--offline", is_flag=True, default=False,
              help="Fail (exit 8) instead of fetching a folder that is missing.")
@click.option("--force", is_flag=True, default=False,
              help="Replace folders with local edits by their locked files; each is "
                   "copied to .decimal/backup/ first.")
@_yes_option
@_directory_option
@_registry_options
def skills_install(frozen, offline, force, yes, directory, api_key, base_url):
    """Make .agents/skills match the manifest and the lock.

    New entries of .decimal/skills.toml are resolved and installed, entries it no longer
    lists are removed, and missing folders are fetched at their locked version. A version
    is never moved: that is `decimalai skills update`. When every folder matches the lock
    nothing is fetched. To add a skill, run `decimalai skills add <ref>`.

    With --frozen (CI and Docker) the lock must agree with the manifest; missing folders
    are fetched by their exact lock entry and every byte is checked against it.

    \b
    Examples:
        $ decimalai skills install
        $ decimalai skills install --frozen          # in CI, or a Dockerfile
        $ decimalai skills install --frozen --offline
    """
    from .. import skillpkg

    result = skillpkg.install(frozen=frozen, force=force, offline=offline, yes=yes,
                              directory=directory, api_key=api_key or None,
                              base_url=base_url, **_gate())
    _print_result(result, nothing="every skill matches the lock; up to date")
    _exit(result)


# ── update ──────────────────────────────────────────────────────────────────


@click.command("update", epilog=_EXIT_CODES)
@click.argument("name", required=False)
@click.option("--force", is_flag=True, default=False,
              help="Replace folders with local edits; each is copied to .decimal/backup/ "
                   "first, and the path is printed.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Say what would change; change nothing.")
@_yes_option
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the result as JSON (with --dry-run: the plan, for scripts).")
@_directory_option
@_registry_options
def skills_update(name, force, dry_run, yes, as_json, directory, api_key, base_url):
    """Move skills to newer versions.

    With no NAME, every `latest` entry moves to the registry's current version, and pinned
    entries stay. NAME@N or NAME@latest changes that skill's version; NAME alone on a
    pinned skill refreshes its files at the same version. NAME is the folder name or the
    registry name. Each changed folder is replaced whole. If one skill cannot be updated,
    none is.

    \b
    Examples:
        $ decimalai skills update
        $ decimalai skills update acme-refund-policy@4
        $ decimalai skills update --dry-run --json
    """
    from .. import skillpkg

    result = skillpkg.update(name, force=force, dry_run=dry_run, yes=yes, directory=directory,
                             api_key=api_key or None, base_url=base_url, **_gate())
    if as_json:
        _print_json(result)
    else:
        _print_result(result, nothing="every skill is up to date")
    _exit(result)


# ── remove ──────────────────────────────────────────────────────────────────


@click.command("remove", epilog=_EXIT_CODES)
@click.argument("name")
@click.option("--force", is_flag=True, default=False,
              help="Remove a folder with local edits too; it is copied to .decimal/backup/ "
                   "first.")
@_directory_option
def skills_remove(name, force, directory):
    """Take a skill off the project's list.

    NAME is the folder name or the registry name. A registry skill's folder goes too,
    with its manifest and lock entries; nothing changes on the registry (Use links and
    forks stay). A skill you wrote is taken off the [authored] list; its folder stays.

    In a project connected to DecimalAI, an agent that was given the skill keeps it: take
    it off on the agent's page, which this names.

    \b
    Example:
        $ decimalai skills remove acme-refund-policy
    """
    from .. import _authored, _keyless, skillpkg
    from .._evaluation import dashboard_url
    from ..skillpkg.errors import SkillNotManagedError
    from ..skillpkg.project import Project

    project = Project.at(directory) if directory else Project.find()
    link = _keyless.read_link(project) or {}
    agents = [a for a in link.get("agents") or [] if isinstance(a, str)]

    def given_to(agent: str) -> Optional[Dict[str, str]]:
        # Read before the removal changes the list: a link from 0.24 kept no record, and
        # the project's list is its record then. None (unreadable) says it as before.
        try:
            return _keyless._record_of(project, link, agent)
        except Exception:
            return None

    given = {a: given_to(a) for a in agents}

    def how(agent: str) -> str:
        page = f"{dashboard_url(link.get('base_url') or _keyless.base_url())}/agents/{urllib.parse.quote(agent, safe='')}"
        return (f'open {page}#skills, choose "Remove from this agent" in the skill\'s ⋯ menu, then '
                '"Review & apply"')

    def still(*names: Optional[str]) -> None:
        # Only an agent this project gave the skill to keeps it: `skills add --files` in a
        # connected project writes the files and gives no agent anything.
        keep = sorted(a for a, record in given.items()
                      if record is None or any(n in record for n in names if n))
        for agent in keep:
            click.echo(f"  • agent {agent} keeps it on DecimalAI. To take it off: {how(agent)}")

    if name in _authored.listed(project) and name not in _authored.managed(project):
        try:
            _authored.remove(project, name)
        except (ValueError, SkillpkgError) as exc:
            click.echo(f"  ✗ {exc}", err=True)
            raise SystemExit(int(ExitCode.USAGE))
        click.echo(f"  ✓ took {name} off the list in {project.rel(project.manifest_path)}; its "
                   f"folder {project.rel(project.skill_dir(name))} stays")
        still(name)
        return
    result = skillpkg.remove(name, force=force, directory=directory)
    _print_result(result)
    if any(isinstance(problem, SkillNotManagedError) for problem in result.problems):
        # `skills add` in a connected project puts a skill on the agent, not in these files.
        has = sorted(a for a, record in given.items()
                     if any(name in (known, known.rpartition("/")[2]) for known in record or ()))
        for agent in has:
            click.echo(f"  • agent {agent} has it on DecimalAI. To take it off: {how(agent)}")
        if agents and not has:
            click.echo("  • this project's agents get their skills from DecimalAI. "
                       + "\n    ".join(f"To take one off agent {a}: {how(a)}" for a in sorted(agents)))
    if result.ok and result.changes:
        still(name, *(getattr(c, "skill", None) for c in result.changes),
              *(getattr(c, "install_name", None) for c in result.changes))
        gone = {name, *(getattr(c, "skill", None) for c in result.changes)} - {None}
        if gone & _keyless._files_only(link):
            _keyless.record(project, removed=sorted(gone))
    _exit(result)


# ── status ──────────────────────────────────────────────────────────────────

_STATE_GLYPH = {
    "clean": "✓",
    "modified": "✗",
    "missing": "↓",
    "not_installed": "↓",
    "unmanaged": "+",
    "unmanaged_stamped": "+",
    "illegal": "✗",
    "interrupted": "⚠",
}


@click.command("status", epilog=_EXIT_CODES)
@click.argument("skills_dir", required=False, type=click.Path(exists=True, file_okay=False))
@click.option("--remote", is_flag=True, default=False,
              help="Also ask the registry: outdated versions, descriptions changed upstream, "
                   "revoked versions.")
@click.option("--check", is_flag=True, default=False,
              help="For CI: exit 1 when anything has drifted (installed folders, or authored "
                   "skills local_ahead, remote_ahead or conflict); exit 8 when the authored "
                   "check could not reach the platform.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the installed section as JSON.")
@_directory_option
@_registry_options
def skills_status(skills_dir, remote, check, as_json, directory, api_key, base_url):
    """Show the installed skills, and how your own skills compare with the platform.

    Installed: each folder of .agents/skills against the lock (clean, modified, missing,
    unmanaged), the manifest against the lock, an interrupted run, a version 1 lock that
    needs `decimalai skills migrate`. Read-only; only --remote reaches the network.

    Authored: when ./skills exists and an API key is set, each SKILL.md there against
    this checkout's last sync (in_sync, local_ahead, remote_ahead, conflict, local_only).
    If the platform cannot be asked, that is a warning; the exit code changes only with
    --check. With SKILLS_DIR, only the authored section, for that folder. Nothing is
    written.

    \b
    Examples:
        $ decimalai skills status
        $ decimalai skills status --remote --check   # in CI
        $ decimalai skills status ./agents/skills    # authored skills elsewhere
    """
    from .main import _authored_status

    if skills_dir is not None:
        if remote or check or as_json or directory:
            raise click.UsageError(
                "`decimalai skills status DIR` prints the authored skills in DIR only; drop "
                "DIR to use --remote, --check, --json or --directory")
        _authored_status(skills_dir, api_key, base_url)
        return

    from .. import skillpkg
    from ..skillpkg.project import Project

    result = skillpkg.status(remote=remote, check=check, directory=directory,
                             api_key=api_key or None, base_url=base_url, channel="cli")
    if as_json:
        _print_json(result)
        _exit(result)
    if not result.changes and any(isinstance(p, SkillpkgError) for p in result.problems):
        _print_problems(result.problems)   # a refusal (a bad --directory, the network)
        _exit(result)

    behind: List[str] = []
    try:
        project = Project.at(directory) if directory else Project.find()
        where = project.directory
        behind = _left_behind(project, api_key)
    except (OSError, SkillpkgError):
        where = Path(directory or os.getcwd())
    _print_installed(result, where)
    if behind:
        _say_left_behind(behind)

    code = result.exit_code
    authored = Path(directory, "skills") if directory else Path("skills")
    if authored.is_dir():
        click.echo("")
        click.echo(f"  Authored skills ({authored if directory else './skills'}):")
        if api_key:
            counts = _authored_status(str(authored), api_key, base_url,
                                      project_root=directory, combined=True)
            code = _check_code(code, counts, check=check)
        else:
            click.echo("    set DECIMAL_API_KEY to compare them with the platform "
                       "(`decimalai skills sync` uploads them)")
    raise SystemExit(int(code))


def _check_code(code: ExitCode, counts: Optional[Dict[str, int]], *, check: bool) -> ExitCode:
    """The exit code of the combined view, given the authored section's counts (None: failed).

    The authored section never changes the code by itself. With ``check``, its drift
    counts like installed drift (1), and a check that failed is a network failure (8)
    unless drift was already found: then the answer is 1 whatever it would have said.
    """
    from .main import AUTHORED_DRIFT

    if not check or code != ExitCode.OK:
        return code
    if counts is None:
        return ExitCode.NETWORK
    if any(counts.get(state, 0) for state in AUTHORED_DRIFT):
        return ExitCode.PROBLEMS
    return code


def _print_installed(result: Any, where: Path) -> None:
    click.echo(f"  Installed skills ({_ROOT} in {where}):")
    rows = list(result.changes)
    if not rows:
        click.echo("    none; `decimalai skills add <ref>` installs a registry skill")
    for row in rows:
        name = row.install_name or row.skill or "?"
        what = ""
        if row.skill:
            what = row.skill if row.version is None else f"{row.skill} v{row.version}"
            if row.pin == "latest":
                what += " (latest)"
            elif row.pin:
                what += " (pinned)"
        state = row.state.replace("_", " ")
        if row.files:
            state += f": {', '.join(row.files)}"
        elif row.reason:
            state += f": {row.reason}"
        line = f"    {_STATE_GLYPH.get(row.state, '·')} {name:<32s} {what:<40s} {state}"
        if row.remote:
            line += f"  [{'; '.join(row.remote)}]"
        click.echo(line.rstrip())
    for problem in result.problems:
        if isinstance(problem, SkillpkgError):
            click.echo(f"  ✗ {problem}", err=True)
        else:
            glyph = "•" if getattr(problem, "level", None) == "info" else "⚠"
            click.echo(f"  {glyph} {problem}")


# ── verify ──────────────────────────────────────────────────────────────────


@click.command("verify", epilog=_EXIT_CODES)
@click.argument("path", required=False, type=click.Path())
@click.option("--strict", is_flag=True, default=False,
              help="Make the SDK's own rules errors in folders the lock does not list, and "
                   "in PATH.")
@click.option("--json", "as_json", is_flag=True, default=False,
              help="Print the findings as JSON.")
@_directory_option
def skills_verify(path, strict, as_json, directory):
    """Check skill folders the way the native skill loaders read them.

    With no PATH: the project, .agents/skills against .decimal/skills.lock. Every folder
    the lock lists must hold exactly its locked files; folders it does not list are
    checked like PATH.

    With PATH (a skill folder, its SKILL.md, or a folder of skill folders): the format
    rules every loader needs are errors; the SDK's own rules are warnings, or errors with
    --strict. Notices are information, never an error.

    \b
    Examples:
        $ decimalai skills verify
        $ decimalai skills verify ./skills --strict   # CI for a skills repository
    """
    from .. import skillpkg

    result = skillpkg.verify(path, directory=directory, strict=strict)
    if as_json:
        _print_json(result)
        _exit(result)
    counts = {"error": 0, "warning": 0, "notice": 0}
    for problem in result.problems:
        if isinstance(problem, SkillpkgError):
            click.echo(f"  ✗ {problem}", err=True)
            continue
        severity = getattr(problem, "severity", "error")
        counts[severity] = counts.get(severity, 0) + 1
        glyph = {"error": "✗", "warning": "⚠", "notice": "•"}.get(severity, "✗")
        click.echo(f"  {glyph} {problem}")
        fix = getattr(problem, "fix", None)
        if fix:
            click.echo(f"      fix: {fix}")
    if result.ok:
        warned = f"; {counts['warning']} warning(s)" if counts["warning"] else ""
        click.echo(f"  ✓ no errors{warned}")
    elif result.exit_code == ExitCode.PROBLEMS:
        click.echo(f"  {counts['error']} error(s), {counts['warning']} warning(s)")
    _exit(result)


# ── migrate ─────────────────────────────────────────────────────────────────


@click.command("migrate", epilog=_EXIT_CODES)
@click.option("--yes", "-y", is_flag=True, default=False,
              help="Migrate the entries that resolve even when others do not.")
@_directory_option
@_registry_options
def skills_migrate(yes, directory, api_key, base_url):
    """Move a project from a version 1 lock (decimalai 0.14 and older) or an npx lock.

    Writes .decimal/skills.toml and a version 2 lock, and installs every skill again from
    the registry. Old folders inside .agents/skills move to .decimal/migrated-v1/; old
    folders anywhere else stay where they are and are listed. Nothing is deleted. A
    second run does nothing.

    \b
    Example:
        $ decimalai skills migrate
    """
    from .. import skillpkg
    from ..skillpkg.migration import format_table

    result = skillpkg.migrate(directory=directory, yes=yes, api_key=api_key or None,
                              base_url=base_url, channel="cli")
    if result.changes:
        for line in format_table(result.changes).splitlines():
            click.echo(f"  {line}".rstrip())
    elif result.ok and not result.problems:
        click.echo("  ✓ nothing to migrate: the project has no version 1 or npx lock")
    _print_problems(result.problems)
    _exit(result)


# ── pull ────────────────────────────────────────────────────────────────────


def _pull_get(url, **kwargs):
    """GET for the anonymous calls of ``pull`` — one retry on timeout."""
    import httpx

    try:
        return httpx.get(url, timeout=_PULL_HTTP_TIMEOUT, **kwargs)
    except httpx.TimeoutException:
        return httpx.get(url, timeout=_PULL_HTTP_TIMEOUT, **kwargs)


@click.command("pull")
@click.argument("ref")
@click.option("--version", "-v", "version_spec", default=None, metavar="VERSION",
              help="Version to pull: a version number (for example 2) or 'latest' (default).")
@click.option("--out", "out_dir", default=None,
              help="Write the skill to OUT/<install-name>/. Default: the current directory.")
@click.option("--base-url", envvar=["DECIMAL_BASE_URL", "DECIMALAI_BASE_URL"],
              default=_DEFAULT_BASE_URL, show_envvar=True, help="Platform URL")
@click.option("--no-evals", "no_evals", is_flag=True, default=False,
              help="Skip the eval.yaml test suite (default: write it when the skill has one).")
@click.option("--stdout", "to_stdout", is_flag=True, default=False,
              help="Print SKILL.md to stdout instead of writing to disk.")
@click.option("--force", is_flag=True, default=False,
              help="Overwrite a folder that holds different files. Files that are not part "
                   "of the skill are left in place.")
def skills_pull(ref, out_dir, base_url, no_evals, to_stdout, force, version_spec):
    """Copy a public registry skill to disk — no signup, no API key.

    Writes the registry's own files for the skill (SKILL.md and its bundled files) to
    OUT/<install-name>/, plus its eval.yaml test suite when it has one. It is a loose
    copy: no lock records it and nothing updates it. To manage a skill in a project
    (locked, updatable, installed in CI), use `decimalai skills add`.

    By default the latest published version is written; --version N writes version N
    instead, for reproducing a result or comparing two versions.

    A folder that already holds different files is left alone (exit 5) unless --force.

    \b
    Examples:
        # Write ./playwright-cli/SKILL.md
        $ decimalai skills pull playwright-cli
    \b
        # Write version 2 of the skill
        $ decimalai skills pull playwright-cli --version 2
    \b
        # Write to a specific path
        $ decimalai skills pull playwright-cli --out ./agents/skills/
    \b
        # Just print the SKILL.md
        $ decimalai skills pull playwright-cli --stdout
    """
    from skillevaluation import skillfmt

    from ..skillpkg.client import RegistryClient

    try:
        with RegistryClient.from_env(base_url=base_url, anonymous=True, channel="cli") as client:
            bundle = client.fetch_registry_bundle(ref, version=version_spec, purpose="pull")
    except SkillpkgError as exc:
        click.echo(f"  ✗ {exc}", err=True)
        raise SystemExit(int(exc.exit_code))

    text = bundle.skill_md.decode("utf-8")
    if to_stdout:
        click.echo(text, nl=False)
        return

    try:
        frontmatter, _ = skillfmt.parse_skill_md_text(text)
    except skillfmt.SkillMdParseError:
        frontmatter = {}
    meta = frontmatter.get("metadata")
    meta = meta if isinstance(meta, dict) else {}
    name = str(meta.get("decimalai-name") or ref)
    version = meta.get("decimalai-version")
    skill_id = bundle.skill_id or meta.get("decimalai-skill-id")
    registry = base_url.rstrip("/") + "/api/v1/registry/skills"

    planned: Dict[str, Tuple[bytes, int]] = {f.path: (f.content, f.mode) for f in bundle.files}
    eval_cases = None
    if not no_evals and skill_id:
        evals = _fetch_eval(f"{registry}/{skill_id}/eval", version=version_spec)
        if evals is not None:
            planned["eval.yaml"] = (evals[0].encode("utf-8"), 0o644)
            eval_cases = evals[1]

    target = Path(out_dir) if out_dir else Path.cwd()
    target = target / bundle.install_name
    _refuse_managed_root(target, bundle.install_name, ref)
    shown = f"v{version}" if version else "(version unknown)"
    try:
        differing, extra = _compare_folder(target, planned)
    except OSError as exc:
        click.echo(f"  ✗ could not read {target}: {exc}", err=True)
        raise SystemExit(int(ExitCode.PROBLEMS))
    complete = all(target.joinpath(*rel.split("/")).is_file() for rel in planned)
    if complete and not differing and not extra:
        click.echo(f"  ✓ {target} already holds {name} {shown}")
    else:
        if (differing or extra) and not force:
            listed = ", ".join((differing + extra)[:5])
            more = f" and {len(differing) + len(extra) - 5} more" if len(differing) + len(extra) > 5 else ""
            click.echo(f"  ✗ {target} already exists and differs from {name} {shown} "
                       f"({listed}{more}); re-run with --force to overwrite it, or pass "
                       "--out for another place", err=True)
            raise SystemExit(int(ExitCode.LOCAL_CHANGES))
        try:
            _write_folder(target, planned)
        except OSError as exc:
            click.echo(f"  ✗ could not write {target}: {exc}", err=True)
            raise SystemExit(int(ExitCode.PROBLEMS))
        click.echo(f"  ✓ Pulled {name} {shown}")
        click.echo(f"    → {target / 'SKILL.md'}")
        bundled = len(bundle.files) - 1
        if bundled:
            click.echo(f"    → {bundled} bundled file(s) (scripts/references/…)")
        if eval_cases is not None:
            click.echo(f"    → {target / 'eval.yaml'} ({eval_cases} test cases)")
        if extra:
            click.echo(f"    note: left in place, not part of the skill: {', '.join(extra)}")
    for missing in bundle.unavailable:
        click.echo(f"    note: not included: {missing.path} ({missing.reason})")
    for note in _fold_tool_notes(bundle.policy_notes):
        click.echo(f"    note: {note}")

    # The quality line and the page slug come from the skill's detail route, which describes
    # the latest version only: leave them out when a version is pinned, so they never
    # describe a different version than the files just written.
    pinned = version_spec not in (None, "latest")
    slug = _print_quality(f"{registry}/{skill_id}") if skill_id and not pinned else None

    click.echo("")
    click.echo("    A loose copy: no lock records it and nothing updates it. To manage it in a")
    click.echo("    project (locked, updatable, installed in CI):")
    click.echo(f"      $ decimalai skills add {shlex.quote(name)}")
    click.echo(f"      {_page(name, skill_id, base_url, slug)}")


def _refuse_managed_root(target: Path, install_name: str, ref: str) -> None:
    """Exit 5 when ``target`` is in the managed root of a project (``--force`` or not).

    A project with ``.decimal/skills.toml`` or ``.decimal/skills.lock`` owns its
    ``.agents/skills``: the lock records every byte there, and a loose copy in it is
    an unmanaged or modified folder that ``install --frozen`` refuses.
    """
    resolved = target.resolve()
    for root in resolved.parents:
        if root.name != "skills" or root.parent.name != ".agents":
            continue
        directory = root.parent.parent
        state = directory / ".decimal"
        if not ((state / "skills.toml").is_file() or (state / "skills.lock").is_file()):
            continue
        listed = False
        if resolved.parent == root:
            from ..skillpkg import lock as _lock
            from ..skillpkg.project import Project

            try:
                listed = install_name in _lock.load(Project.at(directory), missing_ok=True).skills
            except SkillpkgError:
                listed = False
        where = f"{_ROOT} of the project at {directory}"
        if listed:
            fix = ("run `decimalai skills install` there to restore the locked files, or "
                   f"`decimalai skills update {install_name}` for a newer version")
        else:
            fix = (f"run `decimalai skills add {shlex.quote(ref)}` there to install it as a "
                   "managed skill (`decimalai skills install` and `update` keep it current), "
                   "or pass --out somewhere else")
        click.echo(f"  ✗ {target} is inside {where}, which `decimalai skills` manages: its "
                   f"lock records every file there, and a loose copy makes "
                   f"`decimalai skills install --frozen` refuse; {fix}", err=True)
        raise SystemExit(int(ExitCode.LOCAL_CHANGES))


def _fetch_eval(url: str, version: Optional[str] = None) -> Optional[Tuple[str, Any]]:
    """``(eval.yaml text, case count)`` from the registry, or None (no suite, or it failed).

    ``version`` pins the suite to the same version as the SKILL.md: ``--version N`` must not
    pair version N's SKILL.md with the latest version's tests.
    """
    import httpx

    params = {"version": version} if version and version != "latest" else None
    try:
        resp = _pull_get(url, params=params)
    except httpx.HTTPError as exc:
        click.echo(f"  ⚠ eval.yaml fetch failed: {exc} — skipping", err=True)
        return None
    if resp.status_code == 404:  # no eval.yaml authored: the SKILL.md stands on its own
        return None
    if resp.status_code != 200:
        click.echo(f"  ⚠ eval.yaml fetch returned HTTP {resp.status_code} — skipping", err=True)
        return None
    try:
        payload = resp.json() or {}
    except ValueError:
        return None
    text = payload.get("eval_yaml_text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text:
        return None
    return text, payload.get("case_count", 0)


def _compare_folder(target: Path, planned: Dict[str, Tuple[bytes, int]]) -> Tuple[List[str], List[str]]:
    """``(files whose bytes differ, files that are not part of the skill)`` in ``target``.

    A missing file is no difference: writing it loses nothing. ``eval.yaml`` counts only
    when it is about to be written. A symlink, or a file where the folder belongs, is
    refused outright: writing through it would land somewhere else.
    """
    if not os.path.lexists(target):
        return [], []
    if target.is_symlink() or not target.is_dir():
        click.echo(f"  ✗ {target} is not a folder (a file or a symlink); pull writes a "
                   "folder there. Move it away, or pass --out", err=True)
        raise SystemExit(int(ExitCode.LOCAL_CHANGES))
    differing: List[str] = []
    extra: List[str] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in _CLUTTER_DIRS)
        base = Path(dirpath)
        for entry in [*dirnames, *filenames]:
            if (base / entry).is_symlink():
                rel = (base / entry).relative_to(target).as_posix()
                click.echo(f"  ✗ {target}/{rel} is a symlink; pull never writes through one. "
                           "Replace it with the real file, or pass --out", err=True)
                raise SystemExit(int(ExitCode.LOCAL_CHANGES))
        for filename in sorted(filenames):
            if filename in _CLUTTER_FILES or filename.endswith(".pyc"):
                continue
            rel = (base / filename).relative_to(target).as_posix()
            if rel in planned:
                if (base / filename).read_bytes() != planned[rel][0]:
                    differing.append(rel)
            elif rel != "eval.yaml":
                extra.append(rel)
    return differing, extra


def _write_folder(target: Path, planned: Dict[str, Tuple[bytes, int]]) -> None:
    for rel, (data, mode) in planned.items():
        dest = target.joinpath(*rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(data)
        if os.name == "posix":
            os.chmod(dest, stat.S_IMODE(mode))


def _print_quality(url: str) -> Optional[str]:
    """The registry's quality and efficiency lines for the skill; nothing when unavailable.
    Returns the skill's ``url_slug``, which the same answer carries.

    For example: ``SkillScore 87 · +60 pts vs no skill · 96% live pass``.
    SkillScore is the quality composite (benchmark pass, live eval pass, rated trace
    quality). The registry's detail route only reads: it counts no view, install or
    delivery, so this read changes no number.
    """
    import httpx

    try:
        resp = _pull_get(url)
        detail = resp.json() if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(detail, dict):
        return None
    eff = detail.get("effectiveness") or {}
    bench = detail.get("benchmark_summary") or {}
    score = eff.get("skill_score")
    if score is None:
        score = eff.get("avg_effectiveness")  # frozen alias (older backends)
    quality = []
    if score is not None:
        quality.append(f"SkillScore {score * 100:.0f}")
    lift = bench.get("pass_rate_delta_pts")
    if lift is not None:
        quality.append(f"{'+' if lift >= 0 else ''}{lift:.0f} pts vs no skill")
    live_pass = eff.get("avg_pass_rate")
    if live_pass is not None:
        quality.append(f"{live_pass * 100:.0f}% live pass")
    if quality:
        click.echo(f"    {' · '.join(quality)}")
    efficiency = []
    for key, label in (("tokens_delta_pct", "tokens"), ("turns_delta_pct", "turns")):
        value = bench.get(key)
        if value is not None:
            efficiency.append(f"{'+' if value >= 0 else ''}{value:.0f}% {label}")
    if efficiency:
        click.echo(f"\n  Efficiency vs no skill: {' · '.join(efficiency)}")
    slug = detail.get("url_slug")
    return slug if isinstance(slug, str) and slug else None
