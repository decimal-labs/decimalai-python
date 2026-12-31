"""Keyless ``agent_config()``: an agent that runs before there is a DecimalAI account.

With no ``DECIMAL_API_KEY`` (or ``DECIMALAI_API_KEY``) set and ``decimalai.init()``
never called, every ``agent_config()`` runs keyless:

- the prompt is the ``fallback=`` text, or none (the instructions are then the skill
  list alone); ``prompt_source`` is ``"fallback (no key)"``;
- the skill list is the project's: the registry skills ``.decimal/skills.toml`` lists
  under ``[skills]`` (installed in ``.agents/skills``) and the skills you wrote that it
  lists under ``[authored]`` (`decimalai._authored`). ``decimalai skills add`` puts a
  skill on it. Nothing is searched and nothing is added on the agent's behalf: a folder
  in ``.agents/skills`` that is not listed (a Codex or Cursor skill, say) is left out;
- every skill's text is read from disk, so nothing is sent: no traces, no routing
  decisions, no prompt reads, no registry requests.

Adding a key connects the project (:func:`connect`, on the first keyed
``agent_config()`` of each agent): the agent is created when the workspace has none
by that name, and the project's list is copied onto it once: registry skills are
assigned at their pinned versions, and skills you wrote are uploaded to the
organization (not published) and added to it. ``.decimal/link.toml`` records the
workspace and what was copied. From then on the agent's list lives on DecimalAI: the
dashboard and ``decimalai skills add`` change it, and a run never does. A later keyed
start reads only local files and says when the project disagrees with what was copied
(an entry added to ``skills.toml`` by hand, a skill you wrote edited since its upload).
A registry skill ``decimalai skills add --files`` wrote into a connected project is for
coding tools: ``link.toml`` records it under ``[files_only]``, a start does not compare
it with the agent, and an agent that connects later is not given it.
A run with no key in that project raises (:func:`check_link`) rather than quietly running
keyless: that file, committed, is what protects a production deploy that lost its key.
The prompt in the code is never saved to DecimalAI: a saved prompt overrides the
code's, which is exactly what the code's author did not ask for.
"""

from __future__ import annotations

import logging
import os
import shlex
import sys
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from uuid import uuid4

from . import _authored, _run_line

logger = logging.getLogger("decimalai")

#: The link file, in the project's ``.decimal/`` beside ``skills.toml``.
LINK_FILE = "link.toml"

DEFAULT_BASE_URL = "https://api.decimal.ai"

#: The project's skills listed on a run, the platform's menu cap.
_MAX_PROJECT_SKILLS = 20
_MAX_DESCRIPTION_CHARS = 200
#: Routing decisions kept for loads to name (one per run).
_MAX_DECISIONS = 256
#: The body guardrail the platform's router applies per run.
_MAX_LOADED_BODIES = 3
_BODY_CHAR_LIMIT = 24_000

#: The platform's menu, byte for byte, so a keyless model sees what a keyed one does
#: (``_render_stable_menu`` and ``MENU_INSTRUCTION`` in the backend's skill_service).
_MENU_HEADER = ("## Available Skills", "", "| Skill | Description |", "|-------|-------------|")
MENU_INSTRUCTION = (
    "When a skill above applies, follow its instructions and then answer the "
    "user directly. Do not reply with only a statement about which skill you "
    "are using."
)


def base_url() -> str:
    """The registry a keyless process reads: ``DECIMAL_BASE_URL``, as the CLI reads it."""
    url = (os.environ.get("DECIMAL_BASE_URL", "").strip()
           or os.environ.get("DECIMALAI_BASE_URL", "").strip()
           or DEFAULT_BASE_URL)
    return url.rstrip("/")


def _say(line: str) -> None:
    """One line on stderr: what keyless mode just did to the project, or must be told."""
    try:
        sys.stderr.write(f"decimalai: {line}\n")
        sys.stderr.flush()
    except Exception:  # a closed stderr must never cost a run
        pass


# ── relevance: the platform's word-overlap scorer ──────────────────────────────
#
# A port of `_query_terms` / `_lexical_relevance` in the backend's skill_service.py,
# which the platform's own menus use as their word-overlap floor. Ported rather than
# invented so the two agree on what "shares a word" means. With load_skill off, it
# picks the project skill whose text goes into the run's instructions.

_STOPWORDS = frozenset({
    "a", "about", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "does", "for", "from", "get", "give", "had", "has", "have", "how", "i",
    "if", "in", "into", "is", "it", "its", "just", "me", "my", "need", "needs",
    "not", "of", "on", "one", "or", "our", "out", "please", "so", "some",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "up", "us", "use", "using", "want", "wants", "was", "we",
    "were", "what", "when", "which", "who", "why", "will", "with", "would",
    "you", "your",
})
_MIN_TERM_LEN = 3
_PREFIX_FLOOR = 5


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxzh":
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens(text: Optional[str]) -> List[str]:
    out: List[str] = []
    buf: List[str] = []
    for ch in (text or "").lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))
    return [_stem(t) for t in out if len(t) >= _MIN_TERM_LEN]


def query_terms(query: Optional[str]) -> List[str]:
    """The message's distinct content words, stemmed, in order."""
    seen: Set[str] = set()
    terms: List[str] = []
    for t in _tokens(query):
        if t not in _STOPWORDS and t not in seen:
            seen.add(t)
            terms.append(t)
    return terms


def _terms_match(a: str, b: str) -> bool:
    """Equal stems, or a long shared prefix ('cancel' and 'cancellation')."""
    if a == b:
        return True
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    return n >= _PREFIX_FLOOR and n >= min(len(a), len(b)) - 2


def word_overlap(terms: Sequence[str], name: Optional[str], description: Optional[str]) -> float:
    """How much of the message a skill's name and description cover: 2 a name hit, 1 a description hit."""
    name_tokens, desc_tokens = _tokens(name), _tokens(description)
    score = 0.0
    for term in terms:
        if any(_terms_match(term, t) for t in name_tokens):
            score += 2.0
        elif any(_terms_match(term, t) for t in desc_tokens):
            score += 1.0
    return score


# ── the project's skills ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Offer:
    """One skill a run lists: a registry skill installed in the project, or one you wrote."""

    name: str
    description: str
    path: Optional[Path] = None          # its SKILL.md on disk
    version: Optional[int] = None        # the installed registry version; None for one you wrote
    authored: bool = False               # listed under [authored]: a skill you wrote


def _one_line(text: Any) -> str:
    line = " ".join(str(text or "").split()).replace("|", "/")
    if len(line) > _MAX_DESCRIPTION_CHARS:
        line = line[: _MAX_DESCRIPTION_CHARS - 1].rstrip() + "…"
    return line


def project_skills(project: Any = None) -> Dict[str, Offer]:
    """The project's skills, as ``.decimal/skills.toml`` lists them, each read from disk.

    Registry skills: each ``[skills]`` entry the lock has installed, keyed by registry
    name, the name the manifest and the menu use. A skill listed but not installed
    (``decimalai skills install`` not run yet) is left out: there is no text to serve.
    Skills you wrote: each ``[authored]`` name whose ``.agents/skills/<name>/SKILL.md``
    exists and was not installed from the registry, keyed by folder name. Nothing else
    in ``.agents/skills`` is listed.
    """
    return _read_project(project)[0]


def _read_project(project: Any = None) -> Tuple[Dict[str, Offer], List[str], List[str]]:
    """``project_skills()``, and the names listed without text on disk to serve: registry skills,
    then skills you wrote."""
    from .skillpkg import lock as _lock
    from .skillpkg import manifest as _manifest
    from .skillpkg.project import Project
    from .skills import parse_skill_md

    try:
        project = project or Project.find()
        if not project.manifest_path.is_file():
            return {}, [], []
        wanted = _manifest.load(project, missing_ok=True)
        entries = _lock.locked_entries(project) or {}
    except Exception:
        logger.debug("keyless: could not read the project's skills", exc_info=True)
        return {}, [], []

    def read(path: Path) -> Optional[Dict[str, Any]]:
        try:
            return parse_skill_md(str(path)) if path.is_file() else None
        except Exception:
            return None

    out: Dict[str, Offer] = {}
    for install_name, entry in sorted(entries.items()):
        name = entry.get("name")
        if not isinstance(name, str) or name not in wanted:
            continue
        path = project.skill_dir(install_name) / "SKILL.md"
        parsed = read(path)
        if not parsed:
            continue
        out[name] = Offer(name=name, description=_one_line(parsed.get("description")), path=path,
                          version=entry.get("version") if isinstance(entry.get("version"), int) else None)
    absent = sorted(name for name in wanted if name not in out)
    own_absent: List[str] = []
    for name in _authored.listed(project):
        if name in out or name in entries:
            continue  # a registry install of that folder name: the lock's entry is the skill
        path = _authored.skill_md(project, name)
        parsed = read(path)
        if not parsed:
            own_absent.append(name)
            continue
        out[name] = Offer(name=name, description=_one_line(parsed.get("description")), path=path,
                          authored=True)
    return dict(list(out.items())[:_MAX_PROJECT_SKILLS]), absent, own_absent


def _body(offer: Offer) -> Optional[str]:
    from .skills import parse_skill_md

    try:
        parsed = parse_skill_md(str(offer.path)) if offer.path is not None else None
    except Exception:
        logger.debug("keyless: could not read %s", offer.path, exc_info=True)
        return None
    body = (parsed or {}).get("body")
    return body.strip() if isinstance(body, str) and body.strip() else None


def too_long(text: Optional[str]) -> Optional[int]:
    """The length of a skill's instructions when no run can load them, else None."""
    length = len(text or "")
    return length if length > _BODY_CHAR_LIMIT else None


def too_long_to_load(name: str, length: int) -> str:
    """What to say of such a skill, up to what to do about it."""
    return (f"{name} is too long to load: its instructions are {length:,} characters, and a run loads "
            f"{_BODY_CHAR_LIMIT:,} at most. The model sees it listed and can't get its text.")


def _say_too_long(project: Any, names: Optional[Iterable[str]] = None) -> None:
    """Name the project's skills (or ``names`` of them) that no run can load, once per process.
    ``load_skill`` tells the model so, and nobody else heard of it."""
    try:
        found: Dict[str, int] = {}
        for name, offer in project_skills(project).items():
            # The file's size first, so a start doesn't read every skill twice.
            if (names is None or name in set(names)) and offer.path is not None \
                    and offer.path.stat().st_size > _BODY_CHAR_LIMIT:
                length = too_long(_body(offer))
                if length and _once("too long", str(project.directory), name):
                    found[name] = length
        if len(found) == 1:
            _say(f"{too_long_to_load(*found.popitem())} Make it shorter, or split it in two.")
        elif found:
            each = [f"{name} ({length:,})" for name, length in found.items()]
            _say(f"{some(each)} are too long to load: a run loads instructions of {_BODY_CHAR_LIMIT:,} characters "
                 "at most. The model sees them listed and can't get their text. Make them shorter, or split them.")
    except Exception:
        logger.debug("keyless: could not measure the project's skills", exc_info=True)


def render_menu(offers: Sequence[Offer]) -> str:
    """The skill list, as the platform renders it, with its instruction."""
    if not offers:
        return ""
    lines = list(_MENU_HEADER)
    lines.extend(f"| {o.name} | {o.description} |" for o in offers)
    return "\n".join(lines) + "\n\n" + MENU_INSTRUCTION


# ── the router a keyless binding uses ────────────────────────────────────────


class KeylessSkillRouter:
    """Lists and serves a keyless agent's skills: the project's, read from disk.

    It stands where an agent's ``SkillRouter`` stands (`AgentBinding` reads the same few
    methods and attributes), and records nothing: a keyless run is sent nowhere. The
    list is read again on every run, so a skill ``decimalai skills add`` lists while the
    process runs is offered from the next run on.
    """

    def __init__(self, *, project_dir: Optional[str] = None) -> None:
        self.base_url = base_url()
        self._project_dir = project_dir
        self._rail_lock = threading.Lock()
        #: run key -> the routing id its run was given.
        self._run_routing_ids: "OrderedDict[str, str]" = OrderedDict()
        #: run key -> names whose text that run was served.
        self._loads: "OrderedDict[str, Set[str]]" = OrderedDict()
        #: The last run told that skills it lists have no files.
        self._told_absent: Optional[str] = None

    def __repr__(self) -> str:
        return "<KeylessSkillRouter (the project's skills)>"

    def _project(self) -> Any:
        from .skillpkg.project import Project

        return Project.find(self._project_dir)

    # ── one run's list ──────────────────────────────────────
    def build_prompt_parts(
        self, query: Optional[str] = None, *, agent_name: Optional[str] = None,
        inject_body: Optional[bool] = None, scope: Optional[str] = None, **_ignored: Any,
    ) -> Tuple[str, str, Optional[str]]:
        """``(menu, "", routing id)`` for one run, as `SkillRouter.build_prompt_parts`.

        It reports the list as cut, so the binding asks for it on every run (it is a read
        of local files) and its ``load_skill`` takes any name rather than an enum of one
        run's list: a skill listed while the process runs is served on its next run.
        """
        from .skill_router import (
            _last_delivered_names_ctx,
            _last_menu_truncated_ctx,
            _last_offered_names_ctx,
        )

        _run_line.run_started(scope)
        local, *absent = _read_project(self._project())
        if any(absent) and (scope is None or scope != self._told_absent):
            self._told_absent = scope
            _say_absent(agent_name, *absent)
        offers = list(local.values())
        menu = render_menu(offers)
        delivered: List[str] = []
        if inject_body and query:
            # load_skill is off: the best-matching project skill's text goes in the list.
            terms = query_terms(query)
            best = max(local.values(), key=lambda o: word_overlap(terms, o.name, o.description),
                       default=None)
            text = _body(best) if best is not None and word_overlap(
                terms, best.name, best.description) >= 1 else None
            if best is not None and text:
                menu = f"{menu}\n\n## Skill: {best.name}\n\n{text}"
                delivered = [best.name]
        routing_id = f"keyless_{uuid4().hex}"
        self._remember_run_routing(scope, routing_id)
        _last_offered_names_ctx.set([o.name for o in offers])
        _last_menu_truncated_ctx.set(True)
        _last_delivered_names_ctx.set(delivered or None)
        return menu, "", routing_id

    # ── the rails a binding reads and releases ─────────────
    def _remember_run_routing(self, scope: Optional[str], routing_id: Optional[str]) -> None:
        if scope is None or not routing_id:
            return
        with self._rail_lock:
            self._run_routing_ids[scope] = routing_id
            self._run_routing_ids.move_to_end(scope)
            while len(self._run_routing_ids) > _MAX_DECISIONS:
                self._run_routing_ids.popitem(last=False)

    def consume_routing_id(self, scope: Optional[str] = None) -> Optional[str]:
        return None

    def consume_offered_names(self, scope: Optional[str] = None) -> List[str]:
        return []

    def consume_delivered_names(self, scope: Optional[str] = None) -> List[str]:
        return []

    def consume_delivered_versions(self, scope: Optional[str] = None) -> List[Dict[str, str]]:
        return []

    def consume_loaded_names(self, scope: Optional[str] = None) -> List[str]:
        return []

    def consume_loaded_hashes(self, scope: Optional[str] = None) -> Dict[str, str]:
        return {}

    # ── load_skill ──────────────────────────────────────────
    def load_skill(self, name: str, *, agent_name: Optional[str] = None,
                   scope: Optional[str] = None) -> str:
        """One listed skill's text for the model, read from disk.

        Always a string the model can act on, as `SkillRouter.load_skill`. A name the
        project does not list gets "no skill named", whatever sits in ``.agents/skills``.
        """
        name = (name or "").strip()
        if not name:
            return "load_skill error: a skill name is required."
        if scope is not None:
            with self._rail_lock:
                loaded = self._loads.setdefault(scope, set())
                self._loads.move_to_end(scope)
                while len(self._loads) > _MAX_DECISIONS:
                    self._loads.popitem(last=False)
                if name not in loaded and len(loaded) >= _MAX_LOADED_BODIES:
                    return (f"load_skill budget exhausted: at most {_MAX_LOADED_BODIES} skills "
                            "load per turn. Proceed with what is already loaded.")
        offer = project_skills(self._project()).get(name)
        if offer is None:
            return f"load_skill: no skill named {name!r} is available. Use the exact name from the skills menu."
        body = _body(offer)
        if body is None:
            return f"load_skill: {name!r} has no instructions on disk ({offer.path}). Proceed without it."
        if len(body) > _BODY_CHAR_LIMIT:
            return (f"load_skill budget exhausted: the complete body of {name!r} exceeds the "
                    f"{_BODY_CHAR_LIMIT}-character per-body limit. Its instructions were not "
                    "loaded. Proceed with what is already loaded.")
        if scope is not None:
            with self._rail_lock:
                self._loads.setdefault(scope, set()).add(name)
        _run_line.skill_opened(scope, agent_name, name, offer.version, self.base_url)
        return f"## Skill: {name}\n\n{body}"

    def named_skill_texts(self, names: Sequence[str], *, agent_name: Optional[str] = None,
                          ) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]], Dict[str, str]]:
        """``run(skills=[...])`` keyless: each named skill the project lists, read from disk.

        As `SkillRouter.named_skill_texts`; a name the project does not list is
        ``"not found"``, and nothing is recorded or sent.
        """
        local = project_skills(self._project())
        sections: List[Tuple[str, str]] = []
        records: List[Dict[str, Any]] = []
        problems: Dict[str, str] = {}
        for name in names:
            offer = local.get(name)
            body = _body(offer) if offer is not None else None
            if offer is None:
                problems[name] = "not found"
            elif body is None:
                problems[name] = f"no instructions on disk ({offer.path})"
            else:
                sections.append((name, f"## Skill: {name}\n\n{body}"))
                records.append({"name": name, "body": body})
        return sections, records, problems


_router: Optional[KeylessSkillRouter] = None
_router_lock = threading.Lock()


def keyless_router() -> KeylessSkillRouter:
    """The process's keyless router, built on first use."""
    global _router
    with _router_lock:
        if _router is None:
            _router = KeylessSkillRouter()
        return _router


def _reset() -> None:
    """Drop the keyless router and the notices already given (tests)."""
    global _router
    with _router_lock:
        _router = None
    _announced.clear()
    _told.clear()


# ── starting keyless, and the guard ──────────────────────────────────────────

_announced: Set[str] = set()
#: Notices given once per process: (kind, ...) keys.
_told: Set[Tuple[str, ...]] = set()


def _once(*key: str) -> bool:
    """True the first time ``key`` is asked for in this process."""
    if key in _told:
        return False
    _told.add(key)
    return True


def announce(agent_name: str) -> None:
    """Say once per agent that it runs keyless, what it uses, and how to connect it."""
    if agent_name in _announced:
        return
    _announced.add(agent_name)
    skills = ""
    # With files missing it doesn't have the skills the file lists, and each run says which.
    if not any(_read_project()[1:]):
        others = _unlisted()
        skills = (", and its skills are the ones .decimal/skills.toml lists"
                  + (f", not {some(others)} in .agents/skills" if others else "")
                  + " (`decimalai skills add <name>` adds one)")
    _say(f"no DECIMAL_API_KEY, so agent {agent_name!r} runs keyless: no traces{skills}. "
         "Add DECIMAL_API_KEY to connect it.")
    from .skillpkg.project import Project

    _say_too_long(Project.find())


def _say_absent(agent_name: Optional[str], registry: Sequence[str], own: Sequence[str]) -> None:
    """Name the skills this run goes without because the project lists them and lacks their files."""
    who = f"agent {agent_name!r}" if agent_name else "this agent"
    for names, fix in ((registry, "decimalai skills install"),
                       (own, "put .agents/skills/<name>/SKILL.md back, or take it off the list with "
                             "`decimalai skills remove <name>`")):
        if names:
            it, its = ("it", "its") if len(names) == 1 else ("them", "their")
            fix = fix.replace("<name>", shlex.quote(names[0])) if len(names) == 1 else fix
            _say(f"{who} runs without {some(names)}: .decimal/skills.toml lists {it}, but {its} files are "
                 f"missing. To restore {it}: {fix}")


def _unlisted(project: Any = None) -> List[str]:
    """The skill folders in ``.agents/skills`` the project's agents leave out, once per project.

    The folder is shared with coding tools (Codex, Cursor and others read it), so a
    folder there is not on an agent's list until ``decimalai skills add`` puts it there.
    """
    try:
        from .skillpkg.project import Project

        project = project or Project.find()
        names = _authored.unlisted(project)
        return names if names and _once("unlisted", str(project.directory)) else []
    except Exception:
        logger.debug("keyless: could not list the unlisted skill folders", exc_info=True)
        return []


def link_path(project: Any = None) -> Path:
    from .skillpkg.project import Project

    project = project or Project.find()
    return project.state_dir / LINK_FILE


def read_link(project: Any = None) -> Optional[Dict[str, Any]]:
    """``.decimal/link.toml`` as a dict, or None when the project has none.

    A link file that cannot be parsed still counts as a link: it was written by a
    connected project, and treating damage as "never connected" is the quiet failure
    the guard exists to stop.
    """
    from .skillpkg.manifest import _toml

    path = link_path(project)
    if not path.is_file():
        return None
    try:
        data = _toml.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("keyless: %s does not parse", path, exc_info=True)
        return {"damaged": True}
    return data if isinstance(data, dict) else {"damaged": True}


def check_link(agent_name: str) -> None:
    """Refuse to run keyless in a project that was connected to a workspace.

    Raises:
        DecimalConfigError: ``.decimal/link.toml`` exists and no key is set.
    """
    from ._config import DecimalConfigError

    path = link_path()
    link = read_link()
    if link is None:
        return
    where = _link_label(link)
    raise DecimalConfigError(
        f"This project is connected to DecimalAI {where} ({path}), but no API key "
        f"is set, so agent_config({agent_name!r}) would run keyless and lose its saved prompt, "
        "skills and traces. Set DECIMAL_API_KEY (or DECIMALAI_API_KEY) to a key of that "
        "organization. "
        f"To run keyless on purpose, delete {path}."
    )


def _link_label(link: Mapping[str, Any]) -> str:
    """How the guard names a link file's organization and workspace."""
    org = link.get("org_slug") or link.get("org_id")
    workspace = link.get("workspace_id")
    if org and workspace:
        return f"organization {org} (workspace {workspace})"
    if org:
        return f"organization {org}"
    if workspace:
        return f"workspace {workspace}"
    return f"at {link.get('base_url') or DEFAULT_BASE_URL}"


#: What `link.toml` records for a skill you wrote that is on an agent (a registry skill
#: records the spec it was assigned at).
AUTHORED = "authored"


def _assigned(link: Optional[Mapping[str, Any]], agent_name: str) -> Dict[str, str]:
    """What ``link.toml`` records as given to ``agent_name`` from this project: a registry
    name -> the ``.decimal/skills.toml`` spec it was assigned at (``"3"`` or ``"latest"``),
    and a skill you wrote -> ``"authored"``. Empty when there is no record."""
    table = (link or {}).get("assigned")
    given = table.get(agent_name) if isinstance(table, dict) else None
    if not isinstance(given, dict):
        return {}
    return {k: v for k, v in given.items() if isinstance(k, str) and isinstance(v, str)}


def _has_record(link: Optional[Mapping[str, Any]], agent_name: str) -> bool:
    """False for a link written by 0.24, which connected with no record of what it assigned."""
    table = (link or {}).get("assigned")
    return isinstance(table, dict) and isinstance(table.get(agent_name), dict)


def _uploaded(link: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """The ``[uploaded]`` table: a skill you wrote -> the SHA-256 of its instructions as this
    project last uploaded them."""
    table = (link or {}).get("uploaded")
    if not isinstance(table, dict):
        return {}
    return {k: v for k, v in table.items() if isinstance(k, str) and isinstance(v, str)}


def _files_only(link: Optional[Mapping[str, Any]]) -> Set[str]:
    """The ``[files_only]`` table: registry skills ``decimalai skills add --files`` wrote into
    the connected project for coding tools. An agent has one only if it was named."""
    table = (link or {}).get("files_only")
    if not isinstance(table, dict):
        return set()
    return {k for k, v in table.items() if isinstance(k, str) and v is not False}


def _record_of(project: Any, link: Mapping[str, Any], agent_name: str) -> Dict[str, str]:
    """An agent's record, or for a 0.24 link (none kept) what the project lists now: that
    link assigned everything its file listed, so nothing in it is news. A skill ``--files``
    put in the project since was not assigned."""
    if _has_record(link, agent_name):
        return _assigned(link, agent_name)
    skip = _files_only(link)
    record = {name: want.spec for name, want in _wanted(project).items() if name not in skip}
    record.update({name: AUTHORED for name in _authored.listed(project)})
    return record


def _write_link(project: Any, *, url: str, identity: Mapping[str, Optional[str]],
                agents: Sequence[str], assigned: Mapping[str, Mapping[str, str]],
                uploaded: Optional[Mapping[str, str]] = None,
                files_only: Iterable[str] = ()) -> bool:
    """Write ``.decimal/link.toml``; True when its bytes changed. Every caller passes on
    what the file holds, ``[files_only]`` included: a table left out is a table lost."""
    from .skillpkg.manifest import _quote

    lines = [
        "# Written by decimalai on this project's first run with a DecimalAI API key.",
        "# Commit it: in this project, agent_config() with no API key now raises instead",
        "# of running keyless. Delete it to run keyless again.",
        f"base_url = {_quote(url)}",
    ]
    for key in ("org_id", "org_slug", "workspace_id"):
        if identity.get(key):
            lines.append(f"{key} = {_quote(str(identity[key]))}")
    names = sorted(set(agents))
    lines.append("agents = [" + ", ".join(_quote(a) for a in names) + "]")
    lines += [
        "",
        "# What each agent got from this project: the .decimal/skills.toml skills copied onto",
        "# it when it connected, and what `decimalai skills add` has given it since. Its skills",
        "# live on DecimalAI now: the dashboard and `decimalai skills add` change them, and",
        "# editing skills.toml does not.",
    ]
    for agent in names:
        lines.append(f"[assigned.{_quote(agent)}]")
        for name, spec in sorted((assigned.get(agent) or {}).items()):
            lines.append(f"{_quote(name)} = {_quote(spec)}")
    if uploaded:
        lines += [
            "",
            "# The instructions of each skill you wrote, as this project last uploaded them",
            "# (SHA-256). A run says when the file has changed since: `decimalai skills sync`.",
            "[uploaded]",
        ]
        for name, digest in sorted(uploaded.items()):
            lines.append(f"{_quote(name)} = {_quote(digest)}")
    files = sorted(set(files_only))
    if files:
        lines += [
            "",
            "# Skills `decimalai skills add --files` wrote into this project for coding tools",
            "# (Claude Code, Cursor, Codex, Copilot). An agent gets one only when it is named",
            "# with --to-agent: agent_config() does not ask for them, and an agent that connects",
            "# later is not given them. `decimalai skills remove` takes one out.",
            "[files_only]",
        ]
        lines += [f"{_quote(name)} = true" for name in files]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path = link_path(project)
    if path.is_file() and path.read_bytes() == data:
        return False
    project.makedirs(project.state_dir)
    project.write_file(path, data)
    return True


def record(project: Any, *, agent_name: Optional[str] = None,
           assigned: Optional[Mapping[str, str]] = None,
           uploaded: Optional[Mapping[str, str]] = None,
           files_only: Iterable[str] = (), removed: Iterable[str] = ()) -> bool:
    """Add to a connected project's link file what a ``decimalai skills`` command just did:
    skills it gave ``agent_name``, the instructions it uploaded, the registry skills
    ``skills add --files`` wrote into the project (``files_only``), and the ones ``skills
    remove`` took out of it (``removed``, which leave that table). False (nothing written)
    when the project is not connected or its link file cannot be read."""
    link = read_link(project)
    if not link or link.get("damaged"):
        return False
    agents = [a for a in link.get("agents") or [] if isinstance(a, str)]
    if agent_name and agent_name not in agents:
        agents.append(agent_name)
    files = (_files_only(link) | set(files_only)) - set(removed)
    # A 0.24 link's agents are read as given what the project lists: not what --files put there.
    view = {**link, "files_only": dict.fromkeys(files, True)}
    table = {a: _record_of(project, view, a) for a in agents}
    if agent_name and assigned:
        table[agent_name] = {**table.get(agent_name, {}), **assigned}
    identity = {key: link.get(key) for key in ("org_id", "org_slug", "workspace_id")}
    return _write_link(project, url=link.get("base_url") or base_url(), identity=identity,
                       agents=agents, assigned=table, uploaded={**_uploaded(link), **(uploaded or {})},
                       files_only=files)


# ── the first keyed run ──────────────────────────────────────────────────────

#: The longest one request of an agent's first keyed run may take, but for the upload of the skills
#: you wrote. The program is waiting, and what isn't done now is done by the next run.
_FIRST_RUN_WAIT_S = 10.0


def create_agent(agent_name: str) -> bool:
    """Create the agent the key's workspace has no agent by: ``POST /api/v1/agents``.

    No prompt goes with it (the code's prompt is never saved). A 409 means another
    process created it first, which is the same outcome. True when this call created it.
    """
    from ._client import DecimalAPIError, _answer_within
    from ._config import _get_client

    try:
        with _answer_within(_FIRST_RUN_WAIT_S):
            _get_client().create_agent(agent_name)
    except DecimalAPIError as exc:
        if getattr(exc, "status_code", None) != 409:
            raise
        return False
    return True


def say_created(agent_name: str) -> None:
    _say(f"created agent {agent_name!r} in your DecimalAI workspace.")


def say_no_prompt(agent_name: str) -> None:
    """This run created the agent and has no prompt for it: what a misspelt name comes to."""
    _say(f"agent {agent_name!r} is new in your DecimalAI workspace and has no saved prompt, so it runs without one. "
         "If you meant an agent you already have, check the spelling. If not, save a prompt on the agent's page or "
         "pass fallback= to agent_config().")


def _identity(client: Any) -> Optional[Dict[str, Optional[str]]]:
    """Who the key is: its organization (``GET /api/v1/org``) and workspace
    (``GET /api/v1/auth/verify``, None for an organization-wide key). None when the
    key did not verify."""
    payload = client._request_with_retry("GET", "/api/v1/auth/verify").json()
    if not isinstance(payload, dict) or payload.get("api_key_valid") is not True:
        return None

    def text(value: Any) -> Optional[str]:
        return value if isinstance(value, str) and value else None

    org = client._request_with_retry("GET", "/api/v1/org", no_raise_statuses=frozenset({404}))
    org = org.json() if org.status_code == 200 else {}
    org = org if isinstance(org, dict) else {}
    return {"org_id": text(org.get("id")), "org_slug": text(org.get("slug")),
            "workspace_id": text(payload.get("workspace_id"))}


def connect(agent_name: str, *, router: Any, created: bool = False) -> bool:
    """Connect this project to the key's workspace for ``agent_name`` once, then watch it.

    Runs for a project with something to connect: one with a ``.decimal/skills.toml``
    (it lists the project's skills), or whose agent this run just created. The first
    time (the agent is not in ``.decimal/link.toml`` yet) it copies the project's list
    onto the agent: each registry skill is assigned at the version the lock pins (a
    ``"latest"`` entry follows the latest), and each skill you wrote (``[authored]``) is
    uploaded to the organization, not published, and added to the agent. A skill
    ``decimalai skills add --files`` put in the project for coding tools (the link's
    ``[files_only]``) is not copied, and later starts do not ask for it. It then records
    the agent, the key's organization and workspace, and what it copied in
    ``.decimal/link.toml``. From then on the agent's skills live on DecimalAI: every later
    keyed start reads local files only, makes no request, changes nothing, and says once
    per process when the project lists a skill the agent was not given or a skill you
    wrote has changed since its upload. ``router`` is the SkillRouter to copy with, or a
    callable returning it, called only when there is something to copy. Only in a git
    checkout, the one place the file can be committed (a container built from the
    repository carries the committed file); elsewhere each start says which of the project's
    skills the agent does not have (`_say_not_given`). Not in a pull request's step
    (``manifest_only``): it has the files of a change nobody has merged, and the agent it
    names is live. Never raises: a copy that fails is said, and the agent runs either way.
    Returns whether its one line also said that this run ``created`` the agent.
    """
    from ._config import _is_manifest_only
    from .skillpkg.project import Project

    try:
        project = Project.find()
        if not in_git(project):
            return _say_not_given(project, agent_name, created=created)
        if not created and not project.manifest_path.is_file():
            return False
        link = read_link(project)
        linked = link.get("agents") if isinstance(link, dict) else None
        if isinstance(linked, list) and agent_name in linked:
            _check(project, agent_name, link)
            _say_too_long(project, _record_of(project, link or {}, agent_name))
        elif _is_manifest_only():
            listed = sorted({*_wanted(project), *_own(project)})
            if listed and _once("step", agent_name):
                _say(f"agent {agent_name!r} doesn't get the skills {project.rel(project.manifest_path)} lists "
                     f"({', '.join(listed)}) from this step: what it checks isn't merged yet. A run of the agent in "
                     f"this repository copies them; then commit {project.rel(link_path(project))}.")
        else:
            return _connect(project, agent_name, link if isinstance(link, dict) else None, router,
                            created=created)
    except Exception as exc:
        logger.warning("decimalai: could not connect this project for agent %r (continuing); "
                       "the next run tries again.", agent_name, exc_info=not _unanswered(exc))
    return False


def in_git(project: Any) -> bool:
    """Whether the project is in a git checkout, the one place its link file can be committed."""
    top = project.directory
    return any(os.path.lexists(d / ".git") for d in (top, *top.parents))


def some(names: Sequence[str]) -> str:
    """Up to three names, and how many more there are."""
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def _uncopied(project: Any) -> Tuple[List[str], List[str]]:
    """What the project lists that can't be copied onto an agent from here: registry skills never
    installed (nothing records which version they are), and skills you wrote whose file is gone."""
    from .skillpkg import manifest as _manifest

    if not project.manifest_path.is_file():
        return [], []
    known, own = _wanted(project), {*_own(project), *_authored.managed(project)}
    return (sorted(n for n in _manifest.load(project, missing_ok=True) if n not in known),
            [n for n in _authored.listed(project) if n not in own])


def how_to_give(names: Sequence[str], agent_name: Optional[str] = None) -> str:
    """Outside a git checkout: why an agent on DecimalAI does not have ``names``, and what to do."""
    skill = shlex.quote(names[0]) if len(names) == 1 else "<name>"
    agent = shlex.quote(agent_name) if agent_name else "<agent>"
    # Only there can the record of the copy (.decimal/link.toml) be committed.
    return ("skills are copied to DecimalAI only from a git repository. Run `git init` here and run your "
            f"program again, or run `decimalai skills add {skill} --to-agent {agent}`.")


def left_behind(project: Any) -> List[str]:
    """The skills this project lists that no agent on DecimalAI gets from it, because it is
    neither in a git checkout nor connected."""
    if in_git(project) or read_link(project) is not None:
        return []
    return sorted({*_wanted(project), *_own(project)})


def _say_not_given(project: Any, agent_name: str, *, created: bool) -> bool:
    """Outside a git checkout nothing is copied onto an agent: say so, on every start, while the
    agent lacks a skill the project lists.

    Until 0.32 only the run that created the agent said it. One created before the skill was
    added, or on the website, ran without the skill and without a word. An agent this run did
    not create may have got it another way (``--to-agent``, the dashboard), so DecimalAI is
    asked, once, and nothing is said when it does not answer.
    """
    from ._config import _is_manifest_only

    link = read_link(project)
    linked = link.get("agents") if isinstance(link, dict) else None
    if not created and (_is_manifest_only() or (isinstance(linked, list) and agent_name in linked)):
        return False
    listed = _known_as(project, _files_only(link))
    if listed and not created:
        has = _skills_of(agent_name)
        if has is None:
            return False
        listed = {name: known for name, known in listed.items() if not known & has}
    missing = sorted(listed)
    if not missing or not _once("not given", str(project.directory), agent_name):
        return False
    lacks = (f"created agent {agent_name!r} in your DecimalAI workspace, without" if created
             else f"agent {agent_name!r} doesn't have")
    _say(f"{lacks} {some(missing)}: {how_to_give(missing, agent_name)}")
    return created


def _known_as(project: Any, files: Set[str]) -> Dict[str, Set[str]]:
    """Each skill the project lists for its agents -> the names and ids an agent would have it under."""
    listed: Dict[str, Set[str]] = {
        name: {name, want.skill_id} for name, want in _wanted(project).items() if name not in files}
    listed.update({name: {name} for name in _uncopied(project)[0] if name not in files})
    for folder, descriptor in _own(project).items():
        listed[folder] = {folder, str(descriptor.get("name") or folder)}
    return listed


def _skills_of(agent_name: str) -> Optional[Set[str]]:
    """The names and ids of the skills the agent has on DecimalAI, a skill it has a fork of
    included. None when DecimalAI did not say. One short try: the agent is waiting to run."""
    from urllib.parse import quote

    from ._client import _one_attempt_per_request
    from ._config import _get_client

    try:
        with _one_attempt_per_request():
            rows = _get_client()._request_with_retry(
                "GET", f"/api/v1/agents/{quote(agent_name, safe='')}/skills", timeout=3.0).json()["skills"]
        return {str(row[key]) for row in rows
                for key in ("skill_id", "skill_name", "source_skill_slug") if row.get(key)}
    except Exception:
        logger.debug("keyless: could not read the skills of agent %r", agent_name, exc_info=True)
        return None


@dataclass(frozen=True)
class _Wanted:
    """One ``.decimal/skills.toml`` skill as an assignment: what to send, and what to record."""

    skill_id: str
    pin_version_id: Optional[str]    # None follows the latest
    spec: str                        # the manifest's spec, "3" or "latest"
    label: str                       # how a message names it


def _wanted(project: Any) -> Dict[str, _Wanted]:
    """The project's skills by registry name: each manifest entry the lock has resolved."""
    from .skillpkg import lock as _lock
    from .skillpkg import manifest as _manifest

    if not project.manifest_path.is_file():
        return {}
    wanted = _manifest.load(project, missing_ok=True)
    out: Dict[str, _Wanted] = {}
    for entry in (_lock.locked_entries(project) or {}).values():
        name = entry.get("name")
        if not isinstance(name, str) or name not in wanted:
            continue
        spec = wanted[name].spec
        pinned = not wanted[name].latest
        out[name] = _Wanted(
            skill_id=str(entry["skill_id"]),
            pin_version_id=str(entry["version_id"]) if pinned else None,
            spec=spec,
            label=f"{name} v{entry.get('version')}" if pinned else f"{name} (latest)",
        )
    return out


def _elsewhere(link: Mapping[str, Any], url: str, identity: Mapping[str, Optional[str]]) -> bool:
    """Whether ``link`` names another platform, organization or workspace than this key's."""
    return link.get("base_url") not in (None, url) or any(
        link.get(key) and identity.get(key) and link.get(key) != identity.get(key)
        for key in ("org_id", "workspace_id"))


def _leave_elsewhere(project: Any, link: Mapping[str, Any], url: str,
                     identity: Mapping[str, Optional[str]]) -> None:
    logger.warning(
        "decimalai: %s connects this project to %s at %s; this key is %s at %s. Left "
        "as it is: delete the file to connect the project to this one.",
        link_path(project), _link_label(link), link.get("base_url") or "?",
        _link_label(identity), url)


def _assign(router: Any, agent_name: str, todo: Mapping[str, _Wanted]
            ) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Assign each of ``todo`` to the agent: ``(assigned name -> spec, labels, failures)``.

    A failure is not recorded, so the next keyed start tries it again. No answer at all ends the
    whole copy (`_unanswered`)."""
    from ._client import _answer_within

    done: Dict[str, str] = {}
    labels: List[str] = []
    failed: List[str] = []
    for name, want in sorted(todo.items()):
        try:
            with _answer_within(_FIRST_RUN_WAIT_S):
                router.assign_skill(agent_name, want.skill_id, pin_version_id=want.pin_version_id)
        except Exception as exc:
            if _unanswered(exc):
                raise
            logger.debug("assign_skill failed", exc_info=True)
            failed.append(f"{name} ({str(exc)[:120]})")
            continue
        done[name] = want.spec
        labels.append(want.label)
    return done, labels, failed


def _unanswered(exc: BaseException) -> bool:
    """Whether DecimalAI gave no answer. Then the rest of the copy isn't tried, each part waiting
    out its limit: nothing is recorded, and the next run copies it all."""
    import httpx

    return isinstance(exc, httpx.TransportError) or isinstance(exc.__cause__, httpx.TransportError)


def _say_failed(agent_name: str, failed: Sequence[str]) -> None:
    """Name what the one-time copy could not put on the agent. Nothing retries it: the
    agent's skills live on DecimalAI from now on, so the person adds it there."""
    if failed:
        _say(f"agent {agent_name!r}: could not copy {'; '.join(failed)} onto it. Add "
             f"{'it' if len(failed) == 1 else 'them'} with `decimalai skills add <name>` or on "
             "the agent's page in the dashboard.")


def _own(project: Any) -> Dict[str, Dict[str, Any]]:
    """The skills you wrote that the project lists, by folder name: each parsed SKILL.md."""
    from .skills import parse_skill_md

    managed = _authored.managed(project)
    out: Dict[str, Dict[str, Any]] = {}
    for name in _authored.listed(project):
        if name in managed:
            continue
        path = _authored.skill_md(project, name)
        try:
            descriptor = parse_skill_md(str(path)) if path.is_file() else None
        except Exception:
            descriptor = None
        if descriptor:
            out[name] = descriptor
    return out


def sync_authored(router: Any, items: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    """``POST /skills/sync`` the skills you wrote, the platform's copy winning a conflict.

    ``conflict_policy="remote_wins_on_conflict"`` (with the checkout's ``install_id``):
    a body only this checkout changed is uploaded; one the platform changed is not
    overwritten. A platform from before that policy answers 422, and is asked once more
    with ``newer_wins``, which it has always taken. Any 422 is asked again: the error the
    router raises keeps only the envelope's message ("Request validation failed"), not
    the field it names, and a request refused for another reason is refused again, with
    that second error raised.
    """
    from .skill_router import SkillRouterError

    try:
        return router.sync_skills(items, conflict_policy="remote_wins_on_conflict",
                                  response_mode="diff", **kwargs)
    except SkillRouterError as exc:
        if getattr(exc, "status_code", None) != 422:
            raise
    return router.sync_skills(items, conflict_policy="newer_wins", response_mode="diff", **kwargs)


def kept_off_agent(result: Mapping[str, Any], names: Sequence[str]) -> List[str]:
    """Of ``names`` (synced with ``agent_name``), the ones the platform did not put on the agent.

    The sync's ``added`` list names what went on the agent. A skill missing from it was synced
    but stays off: one deleted on DecimalAI (a sync never brings it back) or a failed add. A
    platform that answers without ``added`` (from before 2026-10-22) is taken at its word.
    """
    if not isinstance(result.get("added"), list):
        return []
    added = {n for n in result["added"] if isinstance(n, str)}
    return [n for n in names if n not in added]


def _upload(project: Any, router: Any, agent_name: str, own: Mapping[str, Dict[str, Any]]
            ) -> Tuple[Dict[str, str], List[str], List[str], Dict[str, str]]:
    """Upload the skills you wrote and add them to the agent, in one sync:
    ``(record, labels, failures, uploaded hashes)``."""
    from skillevaluation import skillfmt

    from ._install import get_install_identity
    from .skill_router import _sync_up_items
    from .skills import _with_local_timestamps

    items, _managed = _sync_up_items(_with_local_timestamps(list(own.values())))
    if not items:
        return {}, [], [], {}
    folder_of = {d.get("name"): folder for folder, d in own.items()}
    try:
        ident = get_install_identity(str(project.directory))
    except Exception:
        ident = {}
    try:
        result = sync_authored(router, items, install_id=ident.get("install_id"),
                               install_label=ident.get("install_label"),
                               agent_name=agent_name, add_to_agent="all")
    except Exception as exc:
        if _unanswered(exc):
            raise
        logger.debug("sync_skills failed", exc_info=True)
        return {}, [], [f"{', '.join(sorted(own))} ({str(exc)[:120]})"], {}
    if result.get("agent_not_found"):
        why = result.get("agent_problem") or "the agent could not be found"
        return {}, [], [f"{', '.join(sorted(own))} ({why})"], {}
    refused = {f.get("name"): f.get("error") for f in result.get("failures") or [] if isinstance(f, dict)}
    actions = {a.get("name"): a for a in result.get("actions") or [] if isinstance(a, dict)}
    off = set(kept_off_agent(result, [i["name"] for i in items if i["name"] not in refused]))
    done: Dict[str, str] = {}
    labels: List[str] = []
    failed: List[str] = []
    uploaded: Dict[str, str] = {}
    for item in items:
        name = item["name"]
        folder = folder_of.get(name, name)
        action = actions.get(name) or {}
        if name in refused or action.get("action") == "failed":
            failed.append(f"{folder} ({refused.get(name) or action.get('error') or 'upload failed'})")
            continue
        if name in off:
            failed.append(f"{folder} (uploaded, but DecimalAI did not add it to the agent: a "
                          f"skill named {name} may be deleted there)")
            continue
        done[folder] = AUTHORED
        if action.get("action") == "pulled":
            # The organization's copy was changed on DecimalAI: it stays, and the agent
            # uses it. Recording its text makes the next start say the file differs.
            uploaded[folder] = skillfmt.body_sha256(action.get("body_markdown") or "")
            labels.append(f"{folder} (DecimalAI's copy, which differs from yours)")
        else:
            uploaded[folder] = skillfmt.body_sha256(item["body_markdown"])
            labels.append(f"{folder} (uploaded)")
    return done, labels, failed, uploaded


def _say_edited(project: Any, agent_name: str, wanted: Mapping[str, _Wanted]) -> None:
    """Name each registry skill whose folder was edited: the agent gets the registry's text."""
    from .skillpkg import fs
    from .skillpkg import lock as _lock

    try:
        entries = _lock.locked_entries(project) or {}
    except Exception:
        return
    for folder, entry in sorted(entries.items()):
        name = entry.get("name")
        if name not in wanted:
            continue
        try:
            state = fs.check_folder(project.skill_dir(folder), entry, name=folder)
        except Exception:
            continue
        if state.state is fs.State.MODIFIED:
            version = entry.get("version")
            text = f"v{version}" if isinstance(version, int) else "version"
            _say(f"{name} was edited in {project.rel(project.skill_dir(folder))}, but agent "
                 f"{agent_name!r} uses the registry's {text}: the edit does not carry over. To "
                 "keep it, fork the skill on DecimalAI (Make a copy, on its page) and give the "
                 "fork to the agent.")


def _connect(project: Any, agent_name: str, link: Optional[Dict[str, Any]], router: Any, *,
             created: bool) -> bool:
    from ._client import _answer_within
    from ._config import _get_client, _get_config

    url = _get_config().base_url.rstrip("/")
    with _answer_within(_FIRST_RUN_WAIT_S):
        identity = _identity(_get_client())
    if identity is None:
        return False
    if link and not link.get("damaged") and _elsewhere(link, url, identity):
        _leave_elsewhere(project, link, url, identity)
        return False
    usable = link if link and not link.get("damaged") else {}
    files = _files_only(usable)
    every = _wanted(project)
    wanted = {name: want for name, want in every.items() if name not in files}
    left_out = sorted(name for name in every if name in files)
    own = _own(project)
    if (wanted or own) and not created and not _can_record(project) and _has_been_given(project, agent_name, files):
        return False
    done: Dict[str, str] = {}
    labels: List[str] = []
    failed: List[str] = []
    uploaded: Dict[str, str] = {}
    if wanted or own:
        router = router() if callable(router) else router
        if router is not None:
            if wanted:
                assigned, said, refused = _assign(router, agent_name, wanted)
                done.update(assigned)
                labels += said
                failed += refused
            if own:
                assigned, said, refused, uploaded = _upload(project, router, agent_name, own)
                done.update(assigned)
                labels += said
                failed += refused
    absent, own_absent = _uncopied(project)
    failed += [f"{name} (not installed here)" for name in absent if name not in files]
    failed += [f"{name} (no {project.rel(_authored.skill_md(project, name))})" for name in own_absent]
    agents = list(usable.get("agents") or []) if isinstance(usable.get("agents"), list) else []
    agents = [a for a in agents if isinstance(a, str)]
    assigned_all = {a: _record_of(project, usable, a) for a in agents}
    assigned_all[agent_name] = done
    kept = {key: identity.get(key) or usable.get(key) for key in ("org_id", "org_slug", "workspace_id")}
    try:
        changed = _write_link(project, url=url, identity=kept, agents=[*agents, agent_name],
                              assigned=assigned_all, uploaded={**_uploaded(usable), **uploaded},
                              files_only=files)
        said_created = created and changed
    except OSError:  # read-only files, as in many containers
        logger.debug("keyless: could not write %s", link_path(project), exc_info=True)
        changed = False
        said_created = _say_not_recorded(project, agent_name, labels, created=created)
    if changed:
        did = (["created it there"] if created else []) + ([f"copied {', '.join(labels)} onto it"] if labels else [])
        copied = f"{' and '.join(did)}. " if did else ""
        copied += _left_out(agent_name, left_out)
        _say(f"connected agent {agent_name!r} to your DecimalAI workspace: {copied}From now on "
             "its skills live on DecimalAI: change them in the dashboard or with `decimalai "
             f"skills add`; editing {project.rel(project.manifest_path)} no longer changes them. "
             f"Wrote {project.rel(link_path(project))}: commit it.")
    _say_edited(project, agent_name, wanted)
    _say_failed(agent_name, failed)
    _say_too_long(project, done)
    return said_created


def _can_record(project: Any) -> bool:
    """Whether the link file can be written. Tried rather than looked up, and nothing is left behind."""
    try:
        folder = project.state_dir if project.state_dir.is_dir() else project.directory
        fd, name = tempfile.mkstemp(prefix=".decimalai-", dir=folder)
        os.close(fd)
        os.unlink(name)
        return True
    except OSError:
        return False


def _has_been_given(project: Any, agent_name: str, files: Set[str]) -> bool:
    """Where no link file can say so, ask DecimalAI whether an earlier start copied the skills.

    An agent with one of them got them then. What it lacks now was taken off it since, or never
    went on, and copying again would put it back and move a version set in the app: it is named
    instead. No answer copies nothing either, and the next start asks again.
    """
    has = _skills_of(agent_name)
    if has is None:
        logger.warning("decimalai: DecimalAI didn't say which skills agent %r has, so this start copied none of "
                       "the project's onto it. The next one asks again.", agent_name)
        return True
    listed = _known_as(project, files)
    missing = sorted(name for name, known in listed.items() if not known & has)
    if len(missing) == len(listed):
        return False
    if missing and _once("missing", agent_name, *missing):
        skill = shlex.quote(missing[0]) if len(missing) == 1 else "<name>"
        _say(f"agent {agent_name!r} doesn't have {some(missing)}, which {project.rel(project.manifest_path)} lists. "
             f"Its skills live on DecimalAI: to add one, use the dashboard or run `decimalai skills add {skill} "
             f"--to-agent {shlex.quote(agent_name)}`.")
    _say_too_long(project, set(listed) - set(missing))
    return True


def _say_not_recorded(project: Any, agent_name: str, copied: Sequence[str], *, created: bool) -> bool:
    """The agent got the project's skills, so this run has them, but the link file that records it
    can't be written: what that means later. Returns whether it said ``created``."""
    if not copied or not _once("not recorded", str(project.directory), agent_name):
        return False
    lead = (f"created agent {agent_name!r} in your DecimalAI workspace and copied {', '.join(copied)} onto it"
            if created else f"copied {', '.join(copied)} onto agent {agent_name!r} in your DecimalAI workspace")
    _say(f"{lead}. From now on its skills live on DecimalAI: change them in the dashboard or with `decimalai skills "
         f"add`. {project.rel(project.state_dir)} can't be written here, so nothing in the project records this: if "
         "you take all of these skills off the agent, the next start copies them again. To record it, run your "
         f"program where the project's files can be written, and commit {project.rel(link_path(project))}.")
    return created


def _left_out(agent_name: str, names: Sequence[str]) -> str:
    """The connect message's sentence on the skills it did not copy because ``--files`` put
    them in the project for coding tools, so a listed skill that is missing is explained."""
    if not names:
        return ""
    if len(names) == 1:
        return (f"Left out {names[0]}, which is in the project for coding tools only (added with "
                f"--files); to give it to this agent: `decimalai skills add {shlex.quote(names[0])} "
                f"--to-agent {shlex.quote(agent_name)}`. ")
    return (f"Left out {', '.join(names)}, which are in the project for coding tools only (added "
            "with --files); to give one to this agent: `decimalai skills add <name> --to-agent "
            f"{shlex.quote(agent_name)}`. ")


def _check(project: Any, agent_name: str, link: Dict[str, Any]) -> None:
    """A connected agent's later keyed start: reads local files only, writes nothing,
    asks nothing. Says once per process what the project lists that the agent was not
    given, and which skills you wrote changed since this project uploaded them. A skill
    ``skills add --files`` put in the project for coding tools (``[files_only]``) is not
    compared: an agent has one only if it was named, at the version it was given."""
    if not _has_record(link, agent_name):
        given = _record_of(project, link, agent_name)  # a 0.24 link: the file is the record
    else:
        given = _assigned(link, agent_name)
    files = _files_only(link)
    wanted = {name: want for name, want in _wanted(project).items() if name not in files}
    listed = [n for n in _authored.listed(project) if _authored.is_own_folder(project, n)]
    manifest = project.rel(project.manifest_path)
    absent = [n for n in _uncopied(project)[0] if n not in files]
    missing = sorted(n for n in (*wanted, *listed, *absent) if n not in given)
    if missing and _once("missing", agent_name, *missing):
        _say(f"agent {agent_name!r} gets its skills from DecimalAI, and {manifest} lists "
             f"{', '.join(missing)}, which it was not given. Add one with `decimalai skills add "
             "<name>` or in the dashboard; editing the file does not.")
    repinned = sorted(n for n, w in wanted.items()
                      if n in given and given[n] not in (w.spec, AUTHORED))
    for name in repinned:
        spec = wanted[name].spec
        if _once("repinned", agent_name, name, spec):
            pin = "the latest version" if spec == "latest" else f"v{spec}"
            _say(f"{manifest} asks for {name} at {pin}; agent {agent_name!r}'s version of it is "
                 f"set on DecimalAI: `decimalai skills add {name}@{spec}` or the dashboard.")
    uploaded = _uploaded(link)
    edited = sorted(n for n in listed if n in uploaded
                    and _authored.body_hash(project, n) not in (None, uploaded[n]))
    if edited and _once("edited", agent_name, *edited):
        one = len(edited) == 1
        _say(f"{', '.join(edited)} in {project.rel(project.skills_root)} "
             f"{'does' if one else 'do'} not match DecimalAI's copy, which agent {agent_name!r} "
             f"uses: run `decimalai skills sync` to sync {'it' if one else 'them'} (a change "
             "made on DecimalAI wins).")
    others = _unlisted(project)
    if others:
        _say(f"{project.rel(project.skills_root)} has skills this project's agents do not use: "
             f"{some(others)}. To give one to agent {agent_name!r}: decimalai skills add <name>")
