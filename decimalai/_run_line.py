"""One line in the terminal after a run: the skill it used, and where to see it.

A skill that works leaves no sign of its own: the program prints the model's answer, as it would
without one. So, for a person at a terminal:

- with an API key, once the run is stored on DecimalAI:
  ``my-agent used playwright-cli v6. See the run: <link>``. The first run a process sends gets its
  link whether it used a skill or not;
- without one, where nothing is sent:
  ``my-agent used playwright-cli v6. Record your runs: <sign-up link>``. Nothing tells the library
  that a keyless run ended, so the line comes when the next run starts, or when the process ends.

"Used" is that the run's model opened the skill, never only that it was offered or pasted in. One
line per run at most. Nothing where stderr is not a terminal, in CI, in a notebook or under pytest;
``DECIMALAI_RUN_LINE=0`` turns it off. A line is never worth an error or a wait: nothing here raises,
and the one request (`learn_workspace`) is made beside the program, which never waits for it.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

logger = logging.getLogger("decimalai")

#: Set to 0, false, no or off, it turns the line off.
SWITCH = "DECIMALAI_RUN_LINE"

#: Skills named in one line; more are counted.
_MAX_NAMED = 3
#: Runs, versions and keys kept in memory.
_MAX_KEPT = 256

_lock = threading.Lock()
_first_run_sent = False
#: (skill name, content hash) -> the version number DecimalAI served it as.
_versions: "OrderedDict[Tuple[str, str], int]" = OrderedDict()
#: API key -> the workspace it opens, None until DecimalAI says (or when it opens several).
_workspaces: Dict[str, Optional[str]] = {}
#: Keyless runs whose line is still to come: run -> (agent, skill -> version, sign-up link).
_waiting: "OrderedDict[str, Tuple[str, Dict[str, Optional[int]], str]]" = OrderedDict()
#: Keyless runs that had their line.
_said: "OrderedDict[str, None]" = OrderedDict()
_at_exit = False


def _reset() -> None:
    """Forget every run (tests)."""
    global _first_run_sent
    with _lock:
        _first_run_sent = False
        for kept in (_versions, _workspaces, _waiting, _said):
            kept.clear()


# ── whether a person is there to read it ─────────────────────────────────────


def _automated() -> bool:
    return "ipykernel" in sys.modules or "pytest" in sys.modules


def _shown() -> bool:
    from .schema.common import SourceType, source_of_a_run

    if os.environ.get(SWITCH, "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if source_of_a_run() is SourceType.TEST or _automated():
        return False
    return bool(sys.stderr is not None and sys.stderr.isatty())


# ── with a key ───────────────────────────────────────────────────────────────


def note_workspace(api_key: str, workspace_id: Any) -> None:
    """The workspace a key opens. A link that names it opens in it, whichever team the browser is in."""
    with _lock:
        if api_key in _workspaces or len(_workspaces) < _MAX_KEPT:
            _workspaces[api_key] = workspace_id if isinstance(workspace_id, str) and workspace_id else None


def learn_workspace(client: Any) -> None:
    """Ask DecimalAI which workspace the key opens, beside the run, when a line may follow it.

    ``init()`` learns it when it checks the key. A program that only sets the key in its
    environment never has it checked. An answer that comes after the first run is stored is
    too late for that run's link, which then opens in the team the browser is in.
    """
    try:
        if client is None or client.api_key in _workspaces or not _shown():
            return
        note_workspace(client.api_key, None)
        threading.Thread(target=_ask_workspace, args=(client,), name="decimalai-run-line", daemon=True).start()
    except Exception:
        logger.debug("run line: could not ask for the key's workspace", exc_info=True)


def _ask_workspace(client: Any) -> None:
    from ._client import _one_attempt_per_request

    try:
        with _one_attempt_per_request():
            answer = client._request_with_retry("GET", "/api/v1/auth/verify", timeout=5.0).json()
        note_workspace(client.api_key, answer.get("workspace_id"))
    except Exception:
        logger.debug("run line: DecimalAI did not say which workspace the key opens", exc_info=True)


def note_version(name: Any, content_hash: Any, version: Any) -> None:
    """The number of the version DecimalAI just served, which a run knows by its hash."""
    if isinstance(name, str) and isinstance(content_hash, str) and isinstance(version, int):
        with _lock:
            _versions[(name, content_hash)] = version
            _versions.move_to_end((name, content_hash))
            while len(_versions) > _MAX_KEPT:
                _versions.popitem(last=False)


def run_stored(client: Any, payload: Any) -> None:
    """DecimalAI stored this run: name the skills it used, and link to it."""
    global _first_run_sent
    try:
        # A run of an evaluation, a replay or a test is not one its author is waiting to see.
        if payload.get("source_type") != "production" or not _shown():
            return
        from . import _config

        if _config._sender._abandoned:
            return  # the process is ending, and stderr with it
        with _lock:
            first, _first_run_sent = not _first_run_sent, True
        used = {name: _version_of(name, payload) for name in payload.get("skills_loaded_by_agent") or []}
        if used or first:
            _say(payload["agent_name"], used, "See the run", _run_link(client, str(payload["id"])))
    except Exception:
        logger.debug("run line: could not name a stored run", exc_info=True)


def _version_of(name: str, payload: Any) -> Optional[int]:
    """The version of ``name`` this run read, or None when it read two or we don't know."""
    found = set()
    for served in payload.get("skills_delivered_versions") or []:
        if served.get("name") == name:
            with _lock:
                number = _versions.get((name, served.get("hash")))
            found.add(number if number is not None else _installed_version(served.get("version_id")))
    return found.pop() if len(found) == 1 else None


def _installed_version(version_id: Any) -> Optional[int]:
    """The number of a version the project has installed: a framework that loads skills from the
    project's folders never asks DecimalAI for their text."""
    from .skillpkg import lock
    from .skillpkg.project import Project

    if not version_id:
        return None
    for entry in (lock.locked_entries(Project.find()) or {}).values():
        if entry.get("version_id") == version_id and isinstance(entry.get("version"), int):
            return int(entry["version"])
    return None


def _run_link(client: Any, run_id: str) -> str:
    from ._evaluation import dashboard_url

    with _lock:
        workspace = _workspaces.get(client.api_key)
    link = f"{dashboard_url(client.base_url)}/traces/{quote(run_id, safe='')}"
    return f"{link}?workspace={quote(workspace, safe='')}" if workspace else link


# ── without a key ────────────────────────────────────────────────────────────


def run_started(run: Optional[str]) -> None:
    """A keyless run began, so the ones before it are over."""
    if _waiting:
        _say_waiting(but=run)


def skill_opened(run: Optional[str], agent_name: Optional[str], name: str, version: Optional[int],
                 base_url: str) -> None:
    """A keyless run's model opened a skill."""
    global _at_exit
    try:
        if run is None or not agent_name or not _shown():
            return
        from ._evaluation import dashboard_url

        with _lock:
            if run in _said:
                return
            # The tag says where the visit came from: a click in a terminal carries nothing else.
            link = f"{dashboard_url(base_url)}/sign-up?utm_source=sdk"
            _waiting.setdefault(run, (agent_name, {}, link))[1][name] = version
            while len(_waiting) > _MAX_KEPT:
                _waiting.popitem(last=False)
            register, _at_exit = not _at_exit, True
        if register:
            atexit.register(_say_waiting)
    except Exception:
        logger.debug("run line: could not note an opened skill", exc_info=True)


def _say_waiting(but: Optional[str] = None) -> None:
    try:
        with _lock:
            over = [run for run in _waiting if run != but]
            lines = [_waiting.pop(run) for run in over]
            for run in over:
                _said[run] = None
            while len(_said) > _MAX_KEPT:
                _said.popitem(last=False)
        for agent_name, used, link in lines:
            _say(agent_name, used, "Record your runs", link)
    except Exception:
        logger.debug("run line: could not name a keyless run", exc_info=True)


# ── the line ─────────────────────────────────────────────────────────────────


def _plain(text: Any) -> str:
    """A name as a terminal can show it: an author's control characters don't reach it."""
    return "".join(c for c in str(text) if c.isprintable())[:80]


def _say(agent_name: str, used: Dict[str, Optional[int]], then: str, link: str) -> None:
    from ._keyless import _say as say

    named: List[str] = [_plain(name) + (f" v{version}" if version is not None else "")
                        for name, version in list(used.items())[:_MAX_NAMED]]
    if len(used) > _MAX_NAMED:
        named.append(f"{len(used) - _MAX_NAMED} more")
    skills = " and ".join([", ".join(named[:-1]), named[-1]] if len(named) > 1 else named)
    say(f"{_plain(agent_name)} {f'used {skills}' if skills else 'ran'}. {then}: {link}")
