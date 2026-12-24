"""Skill discovery and prompt-presence detection for the DecimalAI SDK.

The usage ladder has three rungs: **offered** (the skill's name was in the
prompt), **delivered** (its body reached the model) and **activated** (the
model itself asked for it).

This module answers the first two, and only for skills the SDK did not inject
itself — a harness like Claude Code or Cursor discovers SKILL.md from disk and
injects it without telling us, so the rendered prompt is the only observable
we have. What text in a prompt can establish is that the skill was PUT IN
FRONT of the model. It cannot establish that the model reached for it.

1. **Auto-discovery** — scans for SKILL.md files per the agentskills.io spec.
2. **Prompt-presence detection** — matches rendered prompts against known
   skill content and reports which rung the evidence supports: a name pattern
   alone is *offered*, body-content overlap is *delivered*.
3. **Explicit declaration** — ``instrument(skills=[...])`` or
   ``log_skill_activation()``.

ACTIVATION is deliberately not in that list. It comes only from a direct
selection event, which today means the model calling ``load_skill`` (recorded on
``skills_loaded_by_agent``, which the backend merges into the activation set) or
an explicit ``log_skill_activation()`` / ``decimal.active_skills`` declaration.
On a rail with no such event the activated rung is honestly EMPTY.

Reading a tool-role message as its own activation channel would be a reasonable
addition — the body coming back IS the answer to a request the model made — but
nothing here implements it today, so it is not claimed. A fabricated activation is indistinguishable downstream from a
real one and biases every effectiveness ranking that reads it.

See https://docs.decimal.ai/guides/skills for the full user-facing documentation.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("decimalai.skills")

# Default scan paths for SKILL.md auto-discovery, relative to the project root.
# Covers the project directory every agent runtime reads SKILL.md files from.
# Deduplicated — many agents share `.agents/skills/`.
DEFAULT_SKILL_PATHS = [
    # Primary agent skill directories
    ".agents/skills",          # universal, cursor, copilot, cline, warp, etc.; the managed root
    ".claude/skills",          # claude-code
    ".continue/skills",        # continue
    ".windsurf/skills",        # windsurf
    ".amp/skills",             # amp
    ".augment/skills",         # augment
    ".roo/skills",             # roo
    ".trae/skills",            # trae
    ".melty/skills",           # melty
    ".void/skills",            # void
    ".codebuddy/skills",       # codebuddy
    ".commandcode/skills",     # command-code
    ".cortex/skills",          # cortex
    ".crush/skills",           # crush
    ".factory/skills",         # droid
    # Legacy / alternate
    ".skills",                 # generic fallback
]

# The folder-name grammar every native skill loader accepts: lowercase letters, digits and
# single hyphens, at most 64 characters, a leading digit allowed. Equal to
# `skillevaluation.skillfmt.NAME_RE` / `NAME_MAX` (a test pins it), and kept here so a
# reader without skillevaluation applies the same rule.
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_NAME_MAX = 64

# Global skill dirs (user-wide, not project-scoped)
GLOBAL_SKILL_PATHS = [
    "~/.claude/skills",
    "~/.cursor/skills",
    "~/.copilot/skills",
    "~/.agents/skills",
    "~/.config/agents/skills",
    "~/.gemini/skills",
    "~/.gemini/antigravity/skills",
    "~/.windsurf/skills",
    "~/.continue/skills",
]
# Primary global path (backward compat)
GLOBAL_SKILL_PATH = os.path.expanduser("~/.claude/skills")

# Minimum size for a SKILL.md body to be considered valid
_MIN_BODY_LENGTH = 10


# ── Skill taxonomy ────────────────────────────────────────────
# The taxonomy split from a single 3-way `skill-type` into two orthogonal
# frontmatter fields:
#   - skill-type:  capability | preference   (what kind of skill it is)
#   - skill-scope: public | private          (who is allowed to see it)
# Older on-disk SKILL.md files still spell the pre-split 3-way `skill-type`
# values; each maps to a (type, scope) pair so they keep parsing. Mirrors the
# backend's normalization rule.
_VALID_SKILL_TYPES = {"capability", "preference"}
_VALID_SKILL_SCOPES = {"public", "private"}
_LEGACY_SKILL_TYPES = {
    "model_gap": ("capability", "public"),
    "proprietary": ("capability", "private"),
    "convention": ("preference", "public"),
}


def _resolve_skill_taxonomy(
    raw_type: Any, raw_scope: Any
) -> Tuple[Optional[str], Optional[str]]:
    """Normalize on-disk ``skill-type`` / ``skill-scope`` to the current taxonomy.

    Returns ``(skill_type, skill_scope)`` where each is a canonical new value or
    ``None``:

    - New spellings pass through: ``capability`` | ``preference`` for the type,
      ``public`` | ``private`` for the scope.
    - A LEGACY ``skill-type`` (``model-gap`` / ``proprietary`` / ``convention``)
      resolves to a ``(type, scope)`` pair — so an older SKILL.md keeps working.
    - An explicit ``skill-scope`` always wins over the scope a legacy type
      implies.
    - Anything unrecognized is ignored (never raises).
    """
    skill_type: Optional[str] = None
    skill_scope: Optional[str] = None

    if raw_type:
        norm = str(raw_type).strip().lower().replace("-", "_")
        if norm in _VALID_SKILL_TYPES:
            skill_type = norm
        elif norm in _LEGACY_SKILL_TYPES:
            skill_type, skill_scope = _LEGACY_SKILL_TYPES[norm]

    if raw_scope:
        norm_scope = str(raw_scope).strip().lower().replace("-", "_")
        if norm_scope in _VALID_SKILL_SCOPES:
            skill_scope = norm_scope  # explicit scope overrides legacy-implied

    return skill_type, skill_scope


def discover_skills(
    search_paths: Optional[List[str]] = None,
    *,
    include_global: bool = False,
    project_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Scan for SKILL.md files following the agentskills.io spec.

    Searches project-level directories by default. Global / personal
    skill directories (``~/.claude/skills`` and friends) are OPT-IN.
    Earlier SDK releases defaulted to ``include_global=True``, and
    running ``decimalai skills sync`` from a project with no local skills
    could sweep personal agent-tool skills (e.g.
    ``~/.claude/skills/my-personal-helper``) into the org's skill
    registry. The two concerns are kept separate now: project skills go
    up automatically, personal/global skills are a deliberate opt-in.

    The default paths are read from the working directory and then from the
    PROJECT ROOT, so a script run from a subdirectory finds the repo's skills,
    and a skill in the working directory's own folders wins over one with the
    same name at the root. The project is the one ``decimalai skills`` uses
    (``decimalai.skillpkg.project.find_project``): the search stops at the
    repository's ``.git``, and home is the project only when the working
    directory is home itself.

    In a project where ``decimalai skills install`` has run (a version 2
    ``.decimal/skills.lock``), its ``.agents/skills`` (``decimalai.skills_dir()``)
    is always read, explicit ``search_paths`` or not, because those are skills
    the agent loads natively.

    Results are deduplicated by ``skill_id`` when a folder carries the
    registry's stamp, then by name; the first directory searched wins.

    Args:
        search_paths: Override the list of directories to scan.
            Defaults to project-local paths from ``DEFAULT_SKILL_PATHS``
            (``.claude/skills``, ``.agents/skills``, etc.).
        include_global: Whether to also scan personal/global skill
            directories (``~/.claude/skills``, ``~/.agents/skills``, …).
            Defaults to ``False``, so only project-local skills are
            returned and nothing from your home directory is picked up
            unless you ask for it. Pass ``True`` to include them.
        project_root: The project to read, instead of finding it from the
            working directory. The default paths are read under it, and the
            working directory is not read.

    Returns:
        List of skill descriptors with ``name``, ``description``, ``version``,
        ``hash``, ``stability``, ``category``, ``skill_type``, ``skill_scope``,
        ``invocation``, ``source_path`` and ``body`` keys, plus the registry
        stamp: ``managed``, ``registry_name``, ``skill_id``, ``version_id``
        and ``body_sha256`` (see :func:`parse_skill_md`).
    """
    if search_paths:
        paths = [os.path.expanduser(p) for p in search_paths]
    else:
        paths = _default_search_paths(project_root)
    if include_global:
        paths.extend(os.path.expanduser(p) for p in GLOBAL_SKILL_PATHS)
    managed_root = _managed_skills_root(project_root)
    if managed_root and not any(_same_dir(p, managed_root) for p in paths):
        paths.append(managed_root)

    skills: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_names: Set[str] = set()

    for base_path in paths:
        if not os.path.isdir(base_path):
            continue
        for skill_dir in _find_skill_dirs(base_path):
            skill_md = os.path.join(skill_dir, "SKILL.md")
            if not os.path.isfile(skill_md):
                continue
            try:
                descriptor = parse_skill_md(skill_md)
            except Exception:
                logger.warning("Failed to parse %s", skill_md, exc_info=True)
                continue
            if not descriptor:
                continue
            skill_id = descriptor.get("skill_id")
            if (skill_id and skill_id in seen_ids) or descriptor["name"] in seen_names:
                continue
            skills.append(descriptor)
            seen_names.add(descriptor["name"])
            if skill_id:
                seen_ids.add(skill_id)

    if skills:
        logger.info("Auto-discovered %d skills from SKILL.md files", len(skills))
    return skills


def _default_search_paths(project_root: Optional[str]) -> List[str]:
    """``DEFAULT_SKILL_PATHS`` under the working directory, then under the project root
    when that is somewhere else. The nearer folder comes first, so a package inside a
    monorepo keeps its own ``deploy`` when the root has one too (the first wins).

    When the root IS the working directory the paths stay relative, as they always
    were: a descriptor's ``source_path`` reaches the sync payload, and an absolute one
    would carry the home directory with it.
    """
    if project_root:
        root = os.path.abspath(os.path.expanduser(project_root))
        return [os.path.join(root, p) for p in DEFAULT_SKILL_PATHS]
    try:
        cwd = os.getcwd()
        # Standard library only: `import decimalai` and discovery work without
        # skillevaluation. The search stops at the repository's `.git` and at the home
        # directory, so a `.decimal/` above the repo is never this project.
        from .skillpkg.project import find_project

        root = str(find_project(cwd).directory)
    except OSError:  # the working directory was deleted
        return list(DEFAULT_SKILL_PATHS)
    here = list(DEFAULT_SKILL_PATHS)
    if _same_dir(root, cwd):
        return here
    return here + [os.path.join(root, p) for p in DEFAULT_SKILL_PATHS]


def _managed_skills_root(start: Optional[str] = None) -> Optional[str]:
    """``decimalai.skills_dir()`` from ``start`` (default: the working directory), or None.

    That is the absolute ``.agents/skills`` of a project whose lock is a version 2 lock,
    with no symlink on the way. Every refusal means "no managed root" here: a version 1,
    corrupt or missing lock, a missing or symlinked root, or skillevaluation not being
    installed (the lock module needs it). A reader must not fail because of a lock.
    """
    try:
        from .skillpkg.project import skills_dir

        return str(skills_dir(start))
    except Exception:
        return None


def _same_dir(a: str, b: str) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def _title_from_skill_md(frontmatter: Dict[str, Any], body: str) -> Optional[str]:
    """Human display title for a SKILL.md.

    The SKILL.md / agentskills.io spec has no title field, so prefer an explicit
    ``title:``/``display_name:`` frontmatter key, else lift the body's first H1
    heading (skipping a heading that's itself a bare kebab slug — that adds
    nothing over the slug). Returns None when neither yields a human title.
    """
    title = frontmatter.get("title") or frontmatter.get("display_name")
    if title:
        return str(title)[:200]
    h1 = re.match(r"^#\s+(.+)", body.strip()) if body else None
    if h1:
        heading = h1.group(1).strip()
        # Skip a bare-slug H1 and an instructional-sentence H1 (too long / too
        # many words to be a title) — the registry humanizes the slug instead.
        if (heading
                and not re.fullmatch(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", heading)
                and len(heading) <= 64 and len(heading.split()) <= 7):
            return heading
    return None


def parse_skill_md(path: str) -> Optional[Dict[str, Any]]:
    """Parse a SKILL.md file into a skill descriptor.

    Reads the YAML frontmatter (name, description, metadata.version, plus the
    taxonomy labels category / skill-type / skill-scope / invocation when
    present) and hashes the markdown body. The taxonomy is read from
    ``metadata.decimalai-*`` first, where a registry install keeps it, then
    from the legacy top-level keys.

    A folder installed from the registry carries the registry's stamp in
    ``metadata`` and reads as ``managed``: ``registry_name`` is the skill's
    registry name (the frontmatter ``name`` is its install name), and
    ``skill_id``, ``version_id`` and ``body_sha256`` are the stamped values.
    All four are None on a hand-authored folder. ``hash`` is always the hash of
    the body as read.

    Args:
        path: Absolute or relative path to the SKILL.md file.

    Returns:
        Skill descriptor dict, or None if the file is invalid.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    frontmatter, body = _split_frontmatter(content, path=path)
    if not frontmatter or not body or len(body.strip()) < _MIN_BODY_LENGTH:
        return None

    # Slug source: frontmatter `name:`, else the skill directory's basename —
    # matching the `decimalai skills sync` CLI (cli/main.py), so the same tree
    # syncs identically whether discovered programmatically or via the CLI.
    folder = Path(path).parent.name
    name = (frontmatter.get("name") or "").strip() or folder
    if not name:
        return None

    if not _NAME_RE.match(name) or len(name) > _NAME_MAX:
        logger.warning(
            "Skipping skill '%s' — name does not match agentskills.io spec "
            "(must be 1-64 chars of lowercase a-z, 0-9 and single hyphens)",
            name,
        )
        return None
    if name != folder:
        _warn_once(
            ("folder", os.path.abspath(path)),
            "Skill '%s' in %s: the name differs from its folder '%s'. It is read, but "
            "most native skill loaders require the two to match.",
            name, os.path.dirname(os.path.abspath(path)), folder,
        )

    metadata = frontmatter.get("metadata")
    meta: Dict[str, Any] = metadata if isinstance(metadata, dict) else {}
    version = meta.get("version")

    # Validate description length (spec: 1-1024 chars)
    description = frontmatter.get("description") or ""
    if not isinstance(description, str):
        description = str(description)
    if len(description) > 1024:
        logger.warning(
            "Skill '%s' description exceeds 1024 chars (%d) — truncating",
            name, len(description),
        )
        description = description[:1024]

    # Taxonomy labels: `skill-type`, the new
    # orthogonal `skill-scope`, and `invocation` frontmatter travel with the
    # descriptor so sync_to_platform can thread them to the platform.
    # `_resolve_skill_taxonomy` accepts the new values (`capability` /
    # `preference`, `public` / `private`) AND the legacy 3-way `skill-type`
    # spellings (`model-gap` / `proprietary` / `convention`), mapping each
    # legacy value to a (type, scope) pair so an older on-disk SKILL.md keeps
    # working. Claude Code's `disable-model-invocation: true` is accepted as
    # `invocation: user` (round-trip both spellings). Absent keys stay None —
    # no default is stamped, so a legacy SKILL.md gains no frontmatter on
    # re-export. A registry install keeps all four in `metadata.decimalai-*`,
    # which `_taxonomy` reads before the top-level keys.
    labels = _taxonomy(frontmatter)
    raw_skill_type = labels["skill_type"] or frontmatter.get("skill_type")
    raw_skill_scope = labels["skill_scope"] or frontmatter.get("skill_scope")
    skill_type, skill_scope = _resolve_skill_taxonomy(raw_skill_type, raw_skill_scope)
    invocation = labels["invocation"]

    # The backend's SyncSkillItem caps category at 100 chars and requires a
    # string — an oversized or nested-map category would 422 the WHOLE sync
    # batch. Clamp here (same pattern as the description cap above) so every
    # surface that syncs a descriptor is covered.
    category = labels["category"]
    raw_category = next(
        (v for v in (meta.get("decimalai-category"), frontmatter.get("category"))
         if v is not None),
        None,
    )
    if category is None and raw_category is not None and not isinstance(raw_category, str):
        logger.warning(
            "Skill '%s' category is not a string (%s) — dropping",
            name, type(raw_category).__name__,
        )
    elif category and len(category) > 100:
        logger.warning(
            "Skill '%s' category exceeds 100 chars (%d) — truncating", name, len(category),
        )
        category = category[:100]
    if not invocation and str(
        frontmatter.get("disable-model-invocation") or ""
    ).strip().lower() in ("true", "yes", "1"):
        invocation = "user"

    # The registry's stamp. The skill id is what makes it one: without it the other
    # decimalai-* keys are not trusted as identity.
    skill_id = _meta_str(meta, "decimalai-skill-id")
    managed = skill_id is not None

    return {
        "name": name,
        "display_name": _title_from_skill_md(frontmatter, body),
        "description": description,
        "version": version,
        "hash": _hash_content(body),
        "stability": "stable",
        "category": category,
        # Already normalized to the current taxonomy by _resolve_skill_taxonomy.
        "skill_type": skill_type,
        "skill_scope": skill_scope,
        "invocation": str(invocation).strip().lower() if invocation else None,
        "source_path": str(Path(path).parent),
        # Retain the body so Tier-2 fuzzy body matching in
        # detect_skills_present_in_prompt can actually fire for auto-discovered
        # skills. Without it the descriptor carried no body and Tier-2 was
        # dead — only Tier-1 name matching ever ran, which caps the whole
        # registry at the OFFERED rung. The body is already read above to
        # compute the hash, so this is no extra I/O.
        "body": body,
        "managed": managed,
        "registry_name": _meta_str(meta, "decimalai-name") if managed else None,
        "skill_id": skill_id,
        "version_id": _meta_str(meta, "decimalai-version-id") if managed else None,
        "body_sha256": _meta_str(meta, "decimalai-body-sha256") if managed else None,
    }


def _meta_str(meta: Dict[str, Any], key: str) -> Optional[str]:
    value = meta.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


class SkillRegistry:
    """Holds discovered skills and supports merge with explicit overrides.

    Priority: explicit skills override auto-discovered skills when names match.
    """

    def __init__(
        self,
        auto_discovered: Optional[List[Dict[str, Any]]] = None,
        explicit: Optional[List[Dict[str, Any]]] = None,
    ):
        self._skills: Dict[str, Dict[str, Any]] = {}

        # Auto-discovered first (lower priority)
        for skill in (auto_discovered or []):
            self._skills[skill["name"]] = skill

        # Explicit overrides (higher priority)
        for skill in (explicit or []):
            self._skills[skill["name"]] = skill

    @property
    def skills(self) -> List[Dict[str, Any]]:
        """Return the merged skill list."""
        return list(self._skills.values())

    @property
    def names(self) -> List[str]:
        """Return sorted skill names."""
        return sorted(self._skills.keys())

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a skill by name."""
        return self._skills.get(name)

    def __len__(self) -> int:
        return len(self._skills)

    def __bool__(self) -> bool:
        return bool(self._skills)


#: Evidence label: ≥ ``fuzzy_threshold`` of the skill's body lines are in the
#: prompt, so the BODY demonstrably reached the model. Supports *delivered*.
EVIDENCE_BODY = "body"

#: Evidence label: only the skill's NAME was found (``[name]``, ``## name``,
#: ``## Skill: name``). A menu row has exactly this shape and carries no body,
#: so the strongest honest claim is *offered*.
EVIDENCE_NAME = "name"


def detect_skills_present_in_prompt(
    rendered_input: Any,
    skill_registry: List[Dict[str, Any]],
    *,
    fuzzy_match: bool = True,
    fuzzy_threshold: float = 0.6,
) -> List[Tuple[str, str]]:
    """Detect which skills are PRESENT in the prompt shown to the model.

    Presence is not activation. This reads system/developer text only — by
    construction it can never see an assistant message or a tool result, which
    are the only places a model-initiated choice shows up. What it establishes
    is that the text was put in front of the model, and the tier that matched
    says which rung of the ladder that supports:

    1. **Name-pattern matching** — ``## Skill: code-review``, ``[code-review]``,
       ``# code-review``. A menu row matches this and carries no body, so on its
       own it supports OFFERED and nothing more. Reported as
       :data:`EVIDENCE_NAME`.
    2. **Fuzzy body matching** (optional, default on) — ≥ ``fuzzy_threshold`` of
       the skill's body lines appear in the prompt, so the body itself reached
       the model. Supports DELIVERED. Reported as :data:`EVIDENCE_BODY`.

    Both tiers are evaluated for every skill, and body evidence wins when both
    match: a ``## Skill: x`` header followed by the real body is a delivery, and
    short-circuiting on the header would have downgraded it to a bare name.

    Args:
        rendered_input: The rendered_input from an LlmCallRecord
            (list of message dicts or string).
        skill_registry: The skill registry list from SkillRegistry.skills.
        fuzzy_match: Enable fuzzy body matching. Default True. Set to False for
            name-pattern matching only — which caps every result at
            :data:`EVIDENCE_NAME`, because nothing then inspects a body.
        fuzzy_threshold: Minimum line-overlap ratio (0.0–1.0) for fuzzy
            matching. Default 0.6 (60% of skill body lines must appear
            in the prompt). Set to 0.0 to effectively disable.

    Returns:
        ``[(skill_name, evidence)]`` in registry order, where evidence is
        :data:`EVIDENCE_BODY` or :data:`EVIDENCE_NAME`.
    """
    if not skill_registry or not rendered_input:
        return []

    system_text = _extract_system_text(rendered_input)
    if not system_text:
        return []

    present: List[Tuple[str, str]] = []
    for skill in skill_registry:
        name = skill.get("name", "")
        if not name:
            continue

        name_hit = _skill_appears_in_text(name, system_text)

        body_hit = False
        if fuzzy_match and fuzzy_threshold > 0.0:
            body = skill.get("body") or skill.get("body_markdown") or ""
            body_hit = bool(
                body and _fuzzy_body_match(body, system_text, fuzzy_threshold)
            )

        # Both facts are reported when both are true, rather than picking a
        # winner. They are INDEPENDENT observations: the name appearing in the
        # prompt means the menu row was shown (offered), the body appearing
        # means the body was shown (delivered), and a SKILL.md pasted whole
        # satisfies both because its own heading carries the name.
        #
        # Collapsing them lost the offered fact whenever a body matched, and the
        # caller then restored it with a blanket delivered->offered fold — which
        # also fired when the name was NOT in the prompt, asserting a menu row
        # that was never shown. Reporting both keeps the true half without
        # inventing the false one.
        if body_hit:
            present.append((name, EVIDENCE_BODY))
        if name_hit:
            present.append((name, EVIDENCE_NAME))

    return present


def infer_prompt_rungs(
    rendered_inputs: Iterable[Any],
    skill_registry: Optional[Sequence[Dict[str, Any]]],
    *,
    router_accounted: Optional[Iterable[str]] = None,
    router_offered: Optional[Iterable[str]] = None,
    router_delivered: Optional[Iterable[str]] = None,
    fuzzy_match: bool = True,
    fuzzy_threshold: float = 0.6,
) -> Tuple[List[str], List[str]]:
    """Infer the offered/delivered rungs from prompt text, for ONE run.

    This is the single entry point every framework adapter uses, so the
    precedence rule below is stated once instead of four times.

    **Precedence.** ``skill_registry`` is fed from DISK, while the router rails
    are fed by the router, and both can be live in one run — a user inside
    Claude Code with disk skills who ALSO uses SkillRouter. When the router
    injects a body for a skill that also exists on disk, this function would
    otherwise match the router's own injection and re-report it. Worse, it
    could re-report it at a DIFFERENT rung: the router knows it only put a menu
    row in the prompt, and a Tier-1 name match on that same menu row would
    promote it to delivered. So any name in ``router_accounted`` — the union of
    this run's offered, delivered and loaded names — is dropped here outright.
    The router observed what it did; a guess must never overwrite an
    observation.

    ``router_accounted`` must be THIS RUN's names. The SkillRouter singleton's
    process-global rails hold a mix of every concurrent run, so subtracting
    those would let one run's routing suppress another run's genuine disk
    skills.

    A registry install sits in a folder named for its INSTALL name
    (``acme-refund-policy``) while the router reports the REGISTRY name
    (``acme/refund-policy``), so a descriptor is subtracted when either its
    ``name`` or its ``registry_name`` was accounted.

    Args:
        rendered_inputs: The ``rendered_input`` of each LLM call in the run.
        skill_registry: Disk-discovered (or explicitly passed) skill
            descriptors.
        router_accounted: Names the router already recorded for this run.
        fuzzy_match: Passed through to :func:`detect_skills_present_in_prompt`.
        fuzzy_threshold: Passed through to
            :func:`detect_skills_present_in_prompt`.

    Returns:
        ``(offered_names, delivered_names)`` — deduped, first-seen order.
        Delivered does NOT imply offered here; callers apply that fold, since
        each adapter already owns the ladder invariant for its own rails.
        Neither list is ever an activation.
    """
    if not skill_registry:
        return [], []

    accounted = {
        n.strip()
        for n in (list(router_accounted or ()) + list(router_offered or ())
                  + list(router_delivered or ()))
        if isinstance(n, str) and n.strip()
    }

    registry = list(skill_registry)
    # Every name a descriptor answers to: its own, and its registry name when installed.
    aliases: Dict[str, Set[str]] = {}
    for skill in registry:
        own = skill.get("name")
        if own:
            aliases.setdefault(own, {own}).add(skill.get("registry_name") or own)
    offered: List[str] = []
    delivered: List[str] = []
    for rendered_input in rendered_inputs or ():
        if not rendered_input:
            continue
        for name, evidence in detect_skills_present_in_prompt(
            rendered_input,
            registry,
            fuzzy_match=fuzzy_match,
            fuzzy_threshold=fuzzy_threshold,
        ):
            if accounted.intersection(aliases.get(name, {name})):
                # The router already accounted for this skill on this run —
                # observed, so never re-inferred.
                #
                # This is a BLANKET subtraction, and per-rung was tried and
                # rejected. Per-rung reads more precise: let a router OFFER be
                # overridden by an inferred DELIVERY, since a harness may have
                # injected a body the router only offered a menu row for. But
                # Tier-2 matches on line overlap, and a menu row whose
                # description echoes a short body scores 100% — so per-rung lets
                # the router's own menu row climb to "delivered", asserting a
                # body reached the model when only the description did.
                #
                # The costs are not symmetric. Blanket LOSES a genuine harness
                # delivery when the same name is on both sides — and names do
                # overlap by construction, because `decimalai skills sync`
                # uploads disk SKILL.md files by name, so this is the common
                # case, not the edge. Per-rung FABRICATES a delivery. A missing
                # rung is a gap; a fabricated one is indistinguishable from a
                # real observation downstream and biases every effectiveness
                # number computed from it. Take the gap.
                #
                # The real fix is upstream: make Tier-2 unable to match a menu
                # row (require body-specific evidence, not line overlap). Until
                # then, blanket.
                continue
            if evidence == EVIDENCE_BODY:
                if name not in delivered:
                    delivered.append(name)
            elif name not in offered:
                offered.append(name)

    # A body seen on one call outranks a bare name seen on another.
    delivered_set = set(delivered)
    offered = [n for n in offered if n not in delivered_set]
    return offered, delivered


# ── Internal Helpers ────────────────────────────────────────


def _find_skill_dirs(base_path: str) -> List[str]:
    """Find directories containing SKILL.md files."""
    dirs = []
    base = Path(base_path)
    if not base.exists():
        return dirs

    # Direct children (e.g., .claude/skills/code-review/SKILL.md)
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "SKILL.md").exists():
            dirs.append(str(child))

    # Also check if SKILL.md is directly in base_path (single-skill dir)
    if (base / "SKILL.md").exists():
        dirs.append(str(base))

    return dirs


def _split_frontmatter(
    content: str, *, path: Optional[str] = None
) -> Tuple[Dict[str, Any], str]:
    """Split YAML frontmatter from markdown body.

    Returns (frontmatter_dict, body_string). If no frontmatter, returns ({}, content).
    The frontmatter is parsed as YAML (see :func:`_parse_frontmatter`); ``path``
    only names the file in a warning.
    """
    content = content.strip()
    if not content.startswith("---"):
        return {}, content

    # Find the closing fence — a line that is exactly "---" (YAML frontmatter
    # delimiter semantics). A raw substring search would mis-split on a "---"
    # that appears inside a frontmatter scalar value (e.g. a description), which
    # truncates the YAML and silently drops the rest of the frontmatter.
    lines = content.split("\n")
    end_line = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_line = i
            break
    if end_line is None:
        return {}, content

    yaml_str = "\n".join(lines[1:end_line]).strip()
    body = "\n".join(lines[end_line + 1:]).strip()

    return _parse_frontmatter(yaml_str, path), body


@functools.lru_cache(maxsize=1)
def _skillfmt() -> Any:
    """``skillevaluation.skillfmt``, or None when it (or PyYAML) is not installed.

    Imported on first use, so importing this module needs nothing outside the
    standard library. Without it the simple reader below is used, and that is
    said once per process.
    """
    try:
        from skillevaluation import skillfmt
    except ImportError:
        logger.warning(
            "SKILL.md frontmatter is read with the simple 'key: value' reader, because "
            "skillevaluation>=0.8.0 (with PyYAML) is not installed: YAML lists, quoted "
            "escapes and the metadata taxonomy are not read. Fix: pip install -U decimalai"
        )
        return None
    return skillfmt


_warned: Set[Any] = set()


def _warn_once(key: Any, msg: str, *args: Any) -> None:
    """Log a warning the first time ``key`` is seen in this process. Discovery runs on
    every ``instrument()`` and, for some adapters, on every trace."""
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(msg, *args)


def _parse_frontmatter(yaml_str: str, path: Optional[str] = None) -> Dict[str, Any]:
    """Frontmatter text -> dict, through ``skillevaluation.skillfmt`` (PyYAML).

    Lists stay lists and quoted escapes are decoded, then the values are made safe
    for the callers, which read these keys as strings and post the dict as JSON
    (see :func:`_normalize_frontmatter`).

    Text that is not YAML, a duplicate key, or a frontmatter that is not a mapping
    falls back to :func:`_parse_simple_yaml` with a warning: hand-authored trees
    contain ``description: Use when: ...``, and discovery has always read them.
    """
    if not yaml_str.strip():
        return {}
    skillfmt = _skillfmt()
    if skillfmt is None:
        return _parse_simple_yaml(yaml_str)
    try:
        data, _ = skillfmt.parse_skill_md_text(f"---\n{yaml_str}\n---\n")
    except skillfmt.SkillMdParseError as exc:
        reason = (str(exc).splitlines() or ["invalid"])[0]
        _warn_once(
            ("yaml", os.path.abspath(path) if path else yaml_str),
            "%s: %s. Reading it as simple 'key: value' lines instead; quote a value that "
            "contains ': ' or starts with a YAML indicator.",
            path or "SKILL.md", reason,
        )
        return _parse_simple_yaml(yaml_str)
    return _normalize_frontmatter(data, yaml_str)


# Keys that format 1 writes as one string, which hand-authored trees often write as a
# YAML list: joined with the separator their callers split on.
_JOINED_KEYS = {"allowed-tools": " ", "allowed_tools": " ", "compatibility": "; "}


def _normalize_frontmatter(data: Dict[Any, Any], yaml_str: str) -> Dict[Any, Any]:
    """Make parsed frontmatter safe for the readers' callers.

    - ``name`` and ``description`` are stripped strings or None (a list or a map
      there is not a name).
    - YAML 1.1 reads ``yes``, ``no``, ``404``, ``1.10`` and ``2024-01-01`` as a
      bool, a number or a date. In ``name``, ``description``, ``category`` and
      every ``metadata`` value, which callers read as strings, they keep the text
      that was written.
    - An unquoted ``description``, ``category`` or ``metadata`` value that YAML
      reads short (see :func:`_plain_values_yaml_cuts`) keeps the text written on
      its line, as the reader before YAML did.
    - ``allowed-tools`` and ``compatibility`` lists are joined into strings.
    - Any other date, datetime or bytes value becomes a string, so the dict
      serializes as JSON (``skills sync`` posts it).
    """
    sources: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None
    cut: Optional[Tuple[Dict[str, str], Dict[str, str]]] = None

    def written(key: str, in_metadata: bool = False) -> Optional[str]:
        nonlocal sources
        if sources is None:
            sources = _scalar_sources(yaml_str)
        return sources[1 if in_metadata else 0].get(key)

    def as_text(value: Any, key: str, in_metadata: bool = False) -> Any:
        if value is None or isinstance(value, (str, dict, list)):
            return value
        text = written(key, in_metadata)
        return text if text is not None else _json_safe(value)

    def as_written(value: Any, key: str, in_metadata: bool = False) -> Any:
        nonlocal cut
        if isinstance(value, (dict, list)):  # YAML read a collection: leave it
            return value
        if cut is None:
            cut = _plain_values_yaml_cuts(yaml_str)
        text = cut[1 if in_metadata else 0].get(key)
        return text if text is not None else as_text(value, key, in_metadata)

    out: Dict[Any, Any] = {}
    for key, value in data.items():
        if key == "name":  # a slug: ` #` or `&` as written could never be one
            value = as_text(None if isinstance(value, (dict, list)) else value, key)
            value = value.strip() if isinstance(value, str) else value
        elif key == "description":
            value = None if isinstance(value, (dict, list)) else as_written(value, key)
            value = value.strip() if isinstance(value, str) else value
        elif key == "category":
            value = as_written(value, key)
        elif key in _JOINED_KEYS and isinstance(value, list):
            value = _JOINED_KEYS[key].join(
                str(_json_safe(v)) for v in value
                if v is not None and not isinstance(v, (dict, list))
            )
        elif key == "metadata" and isinstance(value, dict):
            value = {
                k: (as_written(v, k, True) if isinstance(k, str) else _json_safe(v))
                for k, v in value.items()
            }
        elif isinstance(key, str) and isinstance(value, (datetime.date, bytes)):
            value = as_text(value, key)
        out[key] = _json_safe(value)
    return out


def _scalar_sources(yaml_str: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """The text of each plain scalar at the top level and in ``metadata``, by key."""
    import yaml

    top: Dict[str, str] = {}
    meta: Dict[str, str] = {}
    try:
        root = yaml.compose(yaml_str, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return top, meta
    if not isinstance(root, yaml.MappingNode):
        return top, meta
    for key_node, value_node in root.value:
        if not isinstance(key_node, yaml.ScalarNode):
            continue
        if isinstance(value_node, yaml.ScalarNode):
            top[key_node.value] = value_node.value
        elif key_node.value == "metadata" and isinstance(value_node, yaml.MappingNode):
            for k, v in value_node.value:
                if isinstance(k, yaml.ScalarNode) and isinstance(v, yaml.ScalarNode):
                    meta[k.value] = v.value
    return top, meta


# In a plain scalar, whitespace then `#` starts a comment, and a leading `&` or `*` is an
# anchor or an alias. A value that is only a comment (`key: # note`) is YAML's to read.
_YAML_CUTS = re.compile(r"\S\s+#|^[&*]")
_KEY_LINE = re.compile(r"([\w.-]+):(?:\s(.*))?$")


def _plain_values_yaml_cuts(yaml_str: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """The text written after ``key:`` on its own line, at the top level and in
    ``metadata``, for each unquoted value that YAML reads short: ``issue #123`` reads as
    ``issue``, and ``&escape sequences`` as ``sequences``. Quoted values, block scalars
    (``|``, ``>``) and flow collections (``[``, ``{``) are left out, and so is anything
    on a continuation line."""
    top: Dict[str, str] = {}
    meta: Dict[str, str] = {}
    if "#" not in yaml_str and "&" not in yaml_str and "*" not in yaml_str:
        return top, meta
    in_metadata = False
    child_indent: Optional[int] = None
    for line in yaml_str.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            target = top
            child_indent = None
        elif in_metadata:
            child_indent = indent if child_indent is None else child_indent
            if indent != child_indent:
                continue
            target = meta
        else:
            continue
        match = _KEY_LINE.match(stripped)
        value = (match.group(2) or "").strip() if match else ""
        if indent == 0:
            in_metadata = bool(match) and match.group(1) == "metadata" and (
                not value or value.startswith("#"))
        if match and value and value[0] not in "\"'|>[{" and _YAML_CUTS.search(value):
            target[match.group(1)] = value
    return top, meta


def _json_safe(value: Any) -> Any:
    """Dates and bytes as strings, recursively; everything else unchanged."""
    if isinstance(value, datetime.date):  # datetime is a date
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, dict):
        return {
            (_json_safe(k) if isinstance(k, (datetime.date, bytes)) else k): _json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _taxonomy(frontmatter: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Category, skill type, skill scope and invocation: ``skillfmt.taxonomy`` reads
    ``metadata.decimalai-*`` first, then the top-level keys. Without skillfmt, the
    top-level keys only, as this reader always has."""
    skillfmt = _skillfmt()
    if skillfmt is not None:
        return skillfmt.taxonomy(frontmatter)

    def text(key: str) -> Optional[str]:
        value = frontmatter.get(key)
        return value.strip() if isinstance(value, str) and value.strip() else None

    invocation = text("invocation")
    return {
        "category": text("category"),
        "skill_type": text("skill-type"),
        "skill_scope": text("skill-scope"),
        "invocation": invocation.lower() if invocation else None,
    }


# A YAML block-scalar header: `|` or `>`, then a chomping and an indentation indicator in either
# order (`>-`, `|+`, `>2`, `|2-`), as `description: >-` opens a description on the lines below.
_BLOCK_SCALAR_RE = re.compile(r"^([|>])([0-9]?)([+-]?)([0-9]?)\s*(?:#.*)?$")


def _read_block_scalar(
    lines: List[str], start: int, style: str, explicit_indent: int, chomp: str,
) -> Tuple[str, int]:
    """A top-level block scalar's text, and the index of the first line after it.

    The block owns every following line that is blank or indented. ``|`` keeps the line
    breaks; ``>`` folds a single break into a space and keeps a blank line as a break. Only
    ``+`` keeps a trailing newline: these are one-line display fields. The platform reads
    frontmatter the same way (``skillmd_parser._consume_block_scalar``), so a SKILL.md says
    the same thing on both sides.
    """
    i, raw = start, []
    while i < len(lines):
        line = lines[i]
        if line.strip() and not line[:1].isspace():
            break                          # back at column 0: the next key
        raw.append(line)
        i += 1
    while raw and not raw[-1].strip():
        raw.pop()
    if not raw:
        return "", i
    indent = explicit_indent or min(len(x) - len(x.lstrip(" \t")) for x in raw if x.strip())
    body = [x[indent:] if len(x) >= indent else x.lstrip() for x in raw]
    if style == "|":
        value = "\n".join(body)
    else:
        value = ""
        for n, ln in enumerate(body):
            if n == 0:
                value = ln
            elif not ln.strip():
                value += "\n"
            elif not body[n - 1].strip():
                value += ln
            else:
                value += " " + ln
    if chomp == "+":
        return value + "\n", i
    return value.rstrip("\n"), i


def _parse_simple_yaml(yaml_str: str) -> Dict[str, Any]:
    """Parse simple key: value YAML without external deps.

    Handles basic scalar values, block scalars (``description: >-`` with its text on the
    indented lines below) and simple nested maps (metadata block). Not a full YAML parser,
    but sufficient for SKILL.md frontmatter. It is the fallback for frontmatter that is not
    valid YAML, and the reader when skillevaluation is not installed.

    Before 2026-10-23 it stored a block scalar's header as the value (``description: >-``
    read as ``">-"``) and dropped its text: 17 skills on the platform had ``>-`` as the
    description their agents' menus showed.
    """
    result: Dict[str, Any] = {}
    current_key = None
    current_map: Optional[Dict[str, str]] = None

    lines = yaml_str.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Check for nested map entry (2-space or tab indent)
        if (line.startswith("  ") or line.startswith("\t")) and current_key:
            match = re.match(r'\s+(\w[\w-]*):\s*(.*)', line)
            if match:
                if current_map is None:
                    current_map = {}
                    result[current_key] = current_map
                current_map[match.group(1)] = match.group(2).strip().strip('"').strip("'")
                continue

        # Top-level key: value
        match = re.match(r'([\w-]+):\s*(.*)', stripped)
        if match:
            current_key = match.group(1)
            value = match.group(2).strip()
            current_map = None
            block = _BLOCK_SCALAR_RE.match(value)
            if block:
                style, indent_a, chomp, indent_b = block.groups()
                result[current_key], i = _read_block_scalar(
                    lines, i, style, int(indent_a or indent_b or 0), chomp,
                )
                current_key = None  # its indented lines were its text, not a nested map
            elif value:
                result[current_key] = value.strip('"').strip("'")
            else:
                result[current_key] = None  # Will be replaced if nested map follows

    return result


def _hash_content(text: str) -> str:
    """SHA-256 hash of text content."""
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _extract_system_text(rendered_input: Any) -> str:
    """Extract system/developer message text from rendered_input."""
    if isinstance(rendered_input, str):
        return rendered_input

    if isinstance(rendered_input, list):
        parts = []
        for msg in rendered_input:
            if isinstance(msg, dict):
                role = msg.get("role", "")
                if role in ("system", "developer"):
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        parts.append(content)
        return "\n".join(parts)

    return ""


def _skill_appears_in_text(skill_name: str, text: str) -> bool:
    """Check if a skill's name appears as a reference in the prompt text.

    Looks for patterns like:
    - ## Skill: code-review
    - ## Active Skill: code-review
    - # code-review
    - [code-review]
    """
    if not skill_name or not text:
        return False

    # Direct name reference (case-insensitive)
    patterns = [
        # The trailing (?![\w-]) is load-bearing. Without it a skill named
        # "refund" matches the router's own injected block for a DIFFERENT
        # skill, `## Skill: refund-policy` — so the precedence rule, which
        # subtracts router-accounted names exactly, never removes it and the
        # SDK infers a rung from its own injection under a neighbouring name.
        rf"##?\s+(?:Active\s+)?Skill:\s*{re.escape(skill_name)}(?![\w-])",
        rf"##?\s+{re.escape(skill_name)}(?![\w-])",
        rf"\[{re.escape(skill_name)}\]",
    ]
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True

    return False


def _fuzzy_body_match(skill_body: str, prompt_text: str, threshold: float) -> bool:
    """Check if a skill's body content appears in the prompt text via fuzzy line matching.

    Normalizes both texts (lowercase, strip whitespace), splits the skill body
    into significant lines (>10 chars to skip headers/blanks), and computes
    what fraction of those lines appear as substrings in the prompt.

    Args:
        skill_body: The skill's markdown body content.
        prompt_text: The full system/developer prompt text.
        threshold: Minimum overlap ratio (0.0–1.0).

    Returns:
        True if the line-overlap ratio meets the threshold.
    """
    if not skill_body or not prompt_text:
        return False

    # Normalize both texts
    prompt_lower = prompt_text.lower()

    # Split skill body into significant lines
    body_lines = [
        line.strip().lower()
        for line in skill_body.split("\n")
        if len(line.strip()) > 10  # Skip short lines (headers, blanks, bullets)
    ]

    if not body_lines:
        return False

    # Count how many body lines appear in the prompt
    matches = sum(1 for line in body_lines if line in prompt_lower)
    ratio = matches / len(body_lines)

    return ratio >= threshold


def sync_to_platform(
    api_key: str,
    base_url: str = "https://api.decimal.ai",
    *,
    search_paths: Optional[List[str]] = None,
    include_global: bool = False,
    author: Optional[str] = None,
    conflict_policy: str = "newer_wins",
    agent_name: Optional[str] = None,
    offer_scope: str = "restricted",
) -> Dict[str, Any]:
    """Discover local SKILL.md files and push them to the platform.

    Bridges local skill discovery with the platform skill management API.
    Skills are upserted — existing skills are updated if body changed,
    new skills are created.

    ``include_global`` defaults to ``False`` so a developer's personal
    agent-tool skills (``~/.claude/skills/*``) are NOT swept into the
    org registry by an accidental ``decimalai skills sync``. Set
    ``include_global=True`` to opt back in.

    Folders installed from the registry (``managed`` descriptors, which carry
    the registry's stamp) are never sent: they are someone's registry skill,
    and syncing one would create a private copy of it in your org.

    Args:
        api_key: DecimalAI API key.
        base_url: Platform API base URL.
        search_paths: Override skill search directories.
        include_global: Also scan personal/global skill directories
            (``~/.claude/skills`` etc.). Default ``False`` — opt-in.
        author: Attribution for the upload.
        conflict_policy: Hash-mismatch resolution. Defaults to ``"newer_wins"``
            (git-aware timestamps decide; never blind-clobber a newer remote
            edit). Pass ``"local_wins"`` for CI where the repo is the source of
            truth, or ``"remote_wins"`` to never overwrite.
        agent_name: Add the synced skills to this agent, made if it doesn't exist
            yet, except one a person removed from it on the dashboard. Without it, a
            skill this sync creates is on no agent until you add it to one (unless
            ``offer_scope="workspace"``).
        offer_scope: Which agents get the skills this sync creates (existing skills
            keep theirs): ``"restricted"`` (the default), only the agents you add
            them to; ``"workspace"``, every agent in the org.

    Returns:
        Summary dict with created, updated, unchanged counts.
    """
    from .skill_router import SkillRouter

    discovered = discover_skills(search_paths, include_global=include_global)
    installed = sorted(s["name"] for s in discovered if s.get("managed"))
    if installed:
        logger.info(
            "Not syncing %d skill(s) installed from the DecimalAI registry (%s); "
            "`decimalai skills` manages them",
            len(installed), ", ".join(installed),
        )
        discovered = [s for s in discovered if not s.get("managed")]
    if not discovered:
        logger.info("No local skills discovered — nothing to sync")
        return {"created": 0, "updated": 0, "unchanged": 0}

    # Convert to platform format: include body_markdown from SKILL.md files
    skills_payload = []
    for skill in discovered:
        body = _read_skill_body(skill.get("source_path", ""))
        if not body:
            continue
        skills_payload.append({
            "name": skill["name"],
            "display_name": skill.get("display_name"),
            "description": skill.get("description", skill["name"]),
            "body_markdown": body,
            "category": skill.get("category"),
            "trigger_phrases": skill.get("trigger_phrases"),
            # Taxonomy labels: thread a
            # locally-authored skill's `skill-type` / `skill-scope` /
            # `invocation` frontmatter to the platform. The sync endpoint's
            # Pydantic model ignores unknown fields, so this degrades
            # gracefully across payload-shape iterations.
            "skill_type": skill.get("skill_type"),
            "skill_scope": skill.get("skill_scope"),
            "invocation": skill.get("invocation"),
            # git-aware mtime so a fresh checkout doesn't look "newest" and
            # clobber a more-recent dashboard edit under newer_wins.
            "local_updated_at": _local_updated_at_iso(
                os.path.join(skill.get("source_path", ""), "SKILL.md")
            ),
        })
        bundle = collect_bundle_attachments(skill.get("source_path", ""))
        if bundle:
            skills_payload[-1]["attachments"] = bundle

    if not skills_payload:
        return {"created": 0, "updated": 0, "unchanged": 0}

    router = SkillRouter(api_key=api_key, base_url=base_url)
    # Stamp this checkout's install identity so the platform can flag
    # local/remote drift per install. Best-effort: identity I/O never blocks a
    # sync.
    install_id = install_label = None
    try:
        from ._install import get_install_identity

        identity = get_install_identity()
        install_id = identity.get("install_id")
        install_label = identity.get("install_label")
    except Exception:  # pragma: no cover - identity is non-essential
        pass
    result = router.sync_skills(
        skills_payload,
        author=author,
        # Default newer_wins (not the SDK-level local_wins) so an
        # auto/programmatic sync never blind-overwrites a teammate's more-recent
        # dashboard edit; with git-aware local_updated_at above, the genuinely
        # newer side wins. CI that wants repo-is-truth can pass local_wins.
        conflict_policy=conflict_policy,
        install_id=install_id,
        install_label=install_label,
        agent_name=agent_name,
        add_to_agent="unless_removed" if agent_name else None,
        offer_scope=offer_scope,
    )

    logger.info(
        "Synced %d skills to platform: %s",
        len(skills_payload), result,
    )
    return result


# ── bundle attachments ─────────────────────────────────────────────────────────
# The sync endpoint accepts optional ``attachments`` on an item: bundle-relative path -> text,
# exactly one level deep under one of the four attachment directories (the platform's
# ``VALID_DIRECTORIES``), text only, capped server-side at 50 files / 500 KB each. Until
# 2026-09-13 ``skills sync`` sent SKILL.md and eval.yaml and silently left references/ and
# scripts/ behind — while ``skills pull`` delivered bundles the author had never been able to
# push. Mirrors the platform's own disk loader.
ATTACHMENT_DIRS = ("scripts", "references", "templates", "assets")
MAX_ATTACHMENTS = 50
MAX_ATTACHMENT_BYTES = 500 * 1024


def collect_bundle_attachments(skill_dir: str, left_out: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Bundle files beside SKILL.md that a sync mirrors onto the new version.

    Left out, each with a reason in ``left_out`` (path -> reason), or in the log when that isn't given:
    anything nested deeper than one level (the server rejects the path), files over the size cap, files
    that are not UTF-8 text (the server is text-only), and all past ``MAX_ATTACHMENTS``, in path order so
    the payload is stable across runs. What the system or Python leaves there (``.DS_Store``,
    ``__pycache__``) isn't mentioned.
    """
    from .skillpkg.fs import is_clutter_path

    out: Dict[str, str] = {}
    if not skill_dir:
        return out
    said: Dict[str, str] = {} if left_out is None else left_out
    base = Path(skill_dir)
    for d in ATTACHMENT_DIRS:
        dpath = base / d
        if not dpath.is_dir():
            continue
        for f in sorted(dpath.iterdir()):
            rel = f"{d}/{f.name}"
            if is_clutter_path(rel) or is_clutter_path(f"{rel}/x"):
                continue
            if f.is_dir():
                said[f"{rel}/"] = "a folder"
                continue
            if not f.is_file():
                continue
            try:
                if f.stat().st_size > MAX_ATTACHMENT_BYTES:
                    said[rel] = f"over {MAX_ATTACHMENT_BYTES // 1024} KB"
                    continue
                text = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                said[rel] = "not UTF-8 text"
                continue
            except OSError:
                said[rel] = "can't be read"
                continue
            if len(out) >= MAX_ATTACHMENTS:
                said[rel] = f"over {MAX_ATTACHMENTS} files"
                continue
            out[rel] = text
    if left_out is None and said:
        logger.warning("skills sync: not sent from %s: %s", skill_dir, ", ".join(f"{rel} ({why})" for rel, why in said.items()))
    return {k: out[k] for k in sorted(out)}


#: A path in a SKILL.md, as in ``see `forms.md` `` or ``[mail](./examples/mail.txt)``.
_MENTIONED = re.compile(r"(?<![\w/:.-])(?:\./)?((?:[\w-][\w.-]*/)*[\w-][\w.-]*\.\w+)")


def files_mentioned_elsewhere(skill_dir: str, body: str) -> List[str]:
    """Files beside SKILL.md, outside :data:`ATTACHMENT_DIRS`, that its text points at: a sync doesn't
    send them, so an agent that gets the skill from DecimalAI is pointed at a file it doesn't have."""
    base = Path(skill_dir)
    named = dict.fromkeys(m.group(1) for m in _MENTIONED.finditer(body))
    return [rel for rel in named if rel.split("/")[0] not in ATTACHMENT_DIRS and rel not in ("SKILL.md", "eval.yaml")
            and (base / rel).is_file()]


def _read_skill_body(skill_dir: str) -> Optional[str]:
    """Read the body markdown from a SKILL.md file in the given directory."""
    skill_md = os.path.join(skill_dir, "SKILL.md")
    if not os.path.isfile(skill_md):
        return None

    with open(skill_md, "r", encoding="utf-8") as f:
        content = f.read()

    _, body = _split_frontmatter(content, path=skill_md)
    return body if body and len(body.strip()) >= _MIN_BODY_LENGTH else None


def _local_updated_at_iso(skill_md_path: str) -> Optional[str]:
    """ISO-8601 last-modified time for a SKILL.md, preferring the git commit time
    over the filesystem mtime — but only while the file is CLEAN.

    A fresh ``git clone`` / CI checkout resets every file's mtime to "now", which
    makes an mtime-based ``newer_wins`` sync treat the local copy as newest and
    clobber a more-recent dashboard edit. The git commit time is stable across
    checkouts, so we use it when the file is tracked; otherwise fall back to the
    filesystem mtime. Best-effort — never raises.

    The dirty check is load-bearing, not a nicety. Without it the commit time was
    returned for a file with UNCOMMITTED edits, which inverted the failure this
    function exists to prevent: the author's newest work reported as the OLDEST
    state on disk. Reproduced end-to-end before the fix — commit at 10:00, sync
    (mints remote v1, ``created_at`` 10:01), rewrite the body at 11:00 without
    committing, re-sync: the backend's ``newer_wins`` conflict branch compared
    10:00 >= 10:01, answered "remote wins", and the CLI — ``--apply-pulls``
    defaults on — wrote the v1 body over the 11:00 edit. An hour of uncommitted
    work, gone, with ``↓ <name> → SKILL.md (v1)`` as the only notice. A clean
    clone's files are still clean, so the checkout protection is untouched.
    Guarded by the git-repo cases in ``tests/test_skills_push_cli.py`` and by
    the platform's own bidirectional-sync journey check.
    """
    import datetime as _dt

    if not skill_md_path or not os.path.isfile(skill_md_path):
        return None
    try:
        import subprocess

        _cwd = os.path.dirname(skill_md_path) or "."
        _rel = os.path.basename(skill_md_path)
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", _rel],
            cwd=_cwd, capture_output=True, text=True, timeout=3,
        )
        # Any porcelain output for this path means the working copy differs from
        # HEAD (or is untracked) — the mtime is then the truthful timestamp.
        if not (dirty.returncode == 0 and (dirty.stdout or "").strip()):
            out = subprocess.run(
                ["git", "log", "-1", "--format=%cI", "--", _rel],
                cwd=_cwd, capture_output=True, text=True, timeout=3,
            )
            ts = (out.stdout or "").strip()
            if out.returncode == 0 and ts:
                return ts
    except Exception:  # pragma: no cover - git absent / not a repo / timeout
        pass
    try:
        return _dt.datetime.fromtimestamp(
            os.stat(skill_md_path).st_mtime, tz=_dt.timezone.utc
        ).isoformat()
    except OSError:
        return None


def _with_local_timestamps(skills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add a git-aware ``local_updated_at`` to each skill dict that has a known
    ``source_path`` and doesn't already carry one — so an auto/background
    ``newer_wins`` sync compares real ages instead of falling back to local-wins
    (which silently clobbers newer remote edits). Non-destructive."""
    out: List[Dict[str, Any]] = []
    for s in skills:
        if s.get("local_updated_at") or not s.get("source_path"):
            out.append(s)
            continue
        ts = _local_updated_at_iso(os.path.join(s["source_path"], "SKILL.md"))
        out.append({**s, "local_updated_at": ts} if ts else s)
    return out

