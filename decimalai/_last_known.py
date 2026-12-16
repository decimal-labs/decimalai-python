"""``agent_config(..., last_known=saved)``: run on the last version DecimalAI served.

A process that cannot read its agent from DecimalAI (DecimalAI unreachable when the
config starts, or no API key set) used to run on its ``fallback=`` text with no skills,
or refuse to start in a connected project. An app that keeps its own copy of what
DecimalAI served last (``saved = support.snapshot()``, stored wherever the app stores
things) hands it back here and runs on that copy instead: the same prompt, the same
skill list, the same skill text, at the versions DecimalAI served when the copy was
taken. Nothing in this module talks to DecimalAI.

The copy is plain JSON-ready data, so an app can keep it in its own database and its
backups carry it::

    {"format": "decimalai.agent_snapshot", "version": 1, "agent": "...", "names": [...],
     "taken_at": "2026-12-16T12:00:00+00:00",
     "prompt": {"text": ..., "version": ..., "content_hash": ..., "label": ...} or None,
     "menu": "<the skill list as DecimalAI rendered it>", "menu_skills": [...],
     "menu_cut": false, "always": [...],
     "skills": [{"name", "body", "hash", "skill_id", "version_id", "version"}, ...]}

`SnapshotSkillRouter` stands where an agent's ``SkillRouter`` stands while the config
runs on a copy, as `decimalai._keyless.KeylessSkillRouter` does without a key.
"""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

SNAPSHOT_FORMAT = "decimalai.agent_snapshot"
SNAPSHOT_VERSION = 1

#: A run loads at most this many skills, as the platform's router allows.
_MAX_LOADED_BODIES = 3
_BODY_CHAR_LIMIT = 24_000
#: Runs whose loads are counted.
_MAX_RUNS = 256


def check(snapshot: Any, agent_name: str) -> Dict[str, Any]:
    """``snapshot`` as `agent_config(last_known=...)` uses it: a copy, checked.

    Raises:
        ValueError: not a ``snapshot()`` from this version of decimalai, or another agent's.
    """
    if (not isinstance(snapshot, Mapping) or snapshot.get("format") != SNAPSHOT_FORMAT
            or snapshot.get("version") != SNAPSHOT_VERSION):
        raise ValueError("last_known= takes what support.snapshot() returned, from this version "
                         "of decimalai")
    names = [snapshot.get("agent"), *(snapshot.get("names") or [])]
    if str(agent_name) not in names:
        raise ValueError(f"last_known= is a snapshot of agent {snapshot.get('agent')!r}, "
                         f"not of {agent_name!r}")
    prompt = snapshot.get("prompt")
    skills = snapshot.get("skills")
    if (prompt is not None and not (isinstance(prompt, Mapping) and isinstance(prompt.get("text"), str))) \
            or not isinstance(skills, list) \
            or not all(isinstance(s, Mapping) and isinstance(s.get("name"), str)
                       and isinstance(s.get("body"), str) for s in skills) \
            or not isinstance(snapshot.get("menu"), str):
        raise ValueError("last_known= is damaged: its prompt, skills or skill list is not "
                         "what support.snapshot() writes")
    return copy.deepcopy(dict(snapshot))


def age_seconds(snapshot: Mapping[str, Any]) -> Optional[float]:
    """How long ago the copy was taken, or None when it does not say."""
    try:
        taken = datetime.fromisoformat(str(snapshot.get("taken_at")))
    except (TypeError, ValueError):
        return None
    if taken.tzinfo is None:
        taken = taken.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - taken).total_seconds())


def prompt_of(snapshot: Mapping[str, Any], *, keyless: bool) -> Any:
    """The `SavedPrompt` a config runs on from the copy (``prompt_source`` "decimalai (last known)")."""
    from ._agent import SavedPrompt

    prompt = snapshot.get("prompt") or {}
    version = prompt.get("version")
    return SavedPrompt(
        agent_name=str(snapshot["agent"]),
        system_prompt=prompt.get("text"),
        version_number=version if isinstance(version, int) else None,
        content_hash=prompt.get("content_hash") if isinstance(prompt.get("content_hash"), str) else None,
        label=prompt.get("label") if isinstance(prompt.get("label"), str) else None,
        is_fallback=True,
        stale_age_seconds=age_seconds(snapshot),
        keyless=keyless,
        from_last_known=True,
    )


def section(name: str, body: str) -> str:
    """A skill's text as ``load_skill`` serves it."""
    return f"## Skill: {name}\n\n{body}"


def witness(skill: Mapping[str, Any]) -> Optional[Dict[str, str]]:
    """The version witness a delivery of ``skill`` records, when the copy has its hash."""
    if not isinstance(skill.get("hash"), str) or not skill["hash"]:
        return None
    return {key: skill[key] for key in ("name", "hash", "skill_id", "version_id")
            if isinstance(skill.get(key), str)}


class SnapshotSkillRouter:
    """Lists and serves an agent's skills from its last known copy. Records nothing, sends nothing."""

    def __init__(self, snapshot: Mapping[str, Any]) -> None:
        self._snapshot = snapshot
        self._skills: Dict[str, Mapping[str, Any]] = {s["name"]: s for s in snapshot.get("skills") or []}
        self._rail_lock = threading.Lock()
        self._loads: "OrderedDict[str, Set[str]]" = OrderedDict()

    def __repr__(self) -> str:
        return f"<SnapshotSkillRouter ({self._snapshot.get('agent')!r}, taken {self._snapshot.get('taken_at')})>"

    def skill(self, name: str) -> Optional[Mapping[str, Any]]:
        """One skill of the copy, by name."""
        return self._skills.get(name)

    # ── one run's list ──────────────────────────────────────
    def build_prompt_parts(
        self, query: Optional[str] = None, *, agent_name: Optional[str] = None,
        inject_body: Optional[bool] = None, scope: Optional[str] = None, **_ignored: Any,
    ) -> Tuple[str, str, Optional[str]]:
        """``(the copy's skill list, "", None)``, as `SkillRouter.build_prompt_parts` answers.

        Nothing is ranked. Pasted text (``load_skill`` off) is the agent's only skill, as on
        DecimalAI when a message could not be ranked.
        """
        from .skill_router import (
            _last_always_include_ctx,
            _last_delivered_names_ctx,
            _last_delivered_versions_ctx,
            _last_menu_truncated_ctx,
            _last_offered_names_ctx,
        )

        menu = str(self._snapshot.get("menu") or "")
        names = [n for n in self._snapshot.get("menu_skills") or [] if isinstance(n, str)]
        delivered: List[str] = []
        versions: List[Dict[str, str]] = []
        if inject_body and query and len(names) == 1 and names[0] in self._skills:
            only = self._skills[names[0]]
            menu = f"{menu}\n\n{section(names[0], only['body'])}" if menu else section(names[0], only["body"])
            delivered = [names[0]]
            seen = witness(only)
            versions = [seen] if seen else []
        _last_offered_names_ctx.set(names or None)
        _last_menu_truncated_ctx.set(bool(self._snapshot.get("menu_cut")))
        _last_delivered_names_ctx.set(delivered or None)
        _last_delivered_versions_ctx.set(versions or None)
        always = [n for n in self._snapshot.get("always") or [] if isinstance(n, str)]
        _last_always_include_ctx.set([{"name": n, "version": None} for n in always] or None)
        return menu, "", None

    def always_include_texts(self, rows: List[Dict[str, Any]], *, agent_name: Optional[str] = None,
                             ) -> Tuple[List[Tuple[str, str]], List[Dict[str, str]]]:
        """The always-include skills' text, from the copy."""
        texts: List[Tuple[str, str]] = []
        versions: List[Dict[str, str]] = []
        for row in rows:
            name = row.get("name") if isinstance(row, dict) else None
            skill = self._skills.get(name) if isinstance(name, str) else None
            if skill is None or any(n == name for n, _ in texts):
                continue
            texts.append((name, section(name, skill["body"])))
            seen = witness(skill)
            if seen:
                versions.append(seen)
        return texts, versions

    def named_skill_texts(self, names: Sequence[str], *, agent_name: Optional[str] = None,
                          ) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]], Dict[str, str]]:
        """``run(skills=[...])`` from the copy; a name it lacks is unavailable, not unknown."""
        sections: List[Tuple[str, str]] = []
        records: List[Dict[str, Any]] = []
        problems: Dict[str, str] = {}
        for name in names:
            skill = self._skills.get(name)
            if skill is None:
                problems[name] = "not in the last known copy"
                continue
            sections.append((name, section(name, skill["body"])))
            records.append(dict(skill))
        return sections, records, problems

    # ── the rails a binding reads ───────────────────────────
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
    def load_skill(self, name: str, *, agent_name: Optional[str] = None, scope: Optional[str] = None) -> str:
        """One skill's text for the model, from the copy: always a string the model can act on."""
        name = (name or "").strip()
        if not name:
            return "load_skill error: a skill name is required."
        if scope is not None:
            with self._rail_lock:
                loaded = self._loads.setdefault(scope, set())
                self._loads.move_to_end(scope)
                while len(self._loads) > _MAX_RUNS:
                    self._loads.popitem(last=False)
                if name not in loaded and len(loaded) >= _MAX_LOADED_BODIES:
                    return (f"load_skill budget exhausted: at most {_MAX_LOADED_BODIES} skills "
                            "load per turn. Proceed with what is already loaded.")
        skill = self._skills.get(name)
        if skill is None:
            return f"load_skill: no skill named {name!r} is available. Use the exact name from the skills menu."
        if len(skill["body"]) > _BODY_CHAR_LIMIT:
            return (f"load_skill budget exhausted: the complete body of {name!r} exceeds the "
                    f"{_BODY_CHAR_LIMIT}-character per-body limit. Its instructions were not "
                    "loaded. Proceed with what is already loaded.")
        if scope is not None:
            with self._rail_lock:
                self._loads.setdefault(scope, set()).add(name)
        return section(name, skill["body"])
