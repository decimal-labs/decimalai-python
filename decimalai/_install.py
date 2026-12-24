"""Project-local install identity for per-checkout skill sync divergence.

The platform tracks skill drift per *install* — one checkout / CI workspace.
This module persists a stable, project-local ``install_id`` in
``.decimal/install.json`` (next to the skills lockfile) so the SDK and CLI can
stamp ``POST /skills/sync`` and ``POST /skills/installs/report`` with it. The
backend then knows which install reconciled which version and can flag local /
remote drift.

The id is per-checkout, NOT per-user, so it must not be committed: writing it
also keeps ``.decimal/.gitignore`` listing ``install.json`` and the rest of what
the skills engine keeps under ``.decimal/`` (the engine's own writer does it).
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

# The directory `decimalai skills` keeps its manifest and lock in, so all
# project-local SDK state lives under one dotdir.
STATE_DIR = ".decimal"
INSTALL_FILE = "install.json"


def find_project_root(start: Optional[str] = None) -> str:
    """The project directory for install identity: the one ``decimalai skills`` uses.

    The search walks up from ``start`` (default: the working directory) and stops at
    the repository, the first directory with a ``.git`` entry, and below the home
    directory (home is the project only when ``start`` is home). Within that range it
    prefers a ``.decimal/skills.toml`` or ``.decimal/skills.lock``, then any
    ``.decimal/``, so a run from a subdirectory shares the repo's install_id; then the
    repository root; else ``start``. A ``.decimal/`` above the repository, or in the
    home directory, belongs to something else. See
    :meth:`decimalai.skillpkg.project.Project.find`.
    """
    from .skillpkg.project import find_project  # standard library only

    return str(find_project(start or None).directory)


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _ensure_gitignore(state_dir: Path) -> None:
    """Keep install.json (a per-checkout identity) and the engine's working files out of
    version control.

    Appends whichever lines of :data:`decimalai.skillpkg.project.GITIGNORE_LINES`
    ``.decimal/.gitignore`` lacks, every time, and leaves every line already there; a
    second call changes nothing. The skills engine's writer does it, so there is one
    writer of the file. Identity bookkeeping never fails the call it serves, so a file
    that cannot be written (a symlink, a read-only checkout) is left as it is.
    """
    try:
        from .skillpkg import ops
        from .skillpkg.project import Project

        ops._ensure_gitignore(Project.at(Path(state_dir).parent))
    except Exception:  # noqa: BLE001 - see the docstring
        pass


def _hostname() -> str:
    """This machine's hostname — read ONLY to recognise and strip a label that an
    older version recorded automatically. It is never sent and never stored."""
    try:
        import socket

        return socket.gethostname().strip()
    except Exception:
        return ""


def _default_label() -> Optional[str]:
    """Opt-in label for this install — never machine-identifying by default.

    This used to default to ``socket.gethostname()``, which shipped the
    developer's machine name to the API on every sync. There is no default
    label any more: a label is sent only when the user sets one explicitly
    via ``DECIMALAI_INSTALL_LABEL`` (or passes ``label=`` themselves).
    Without it ``install_label`` stays ``None`` and the key is simply
    omitted from the request body — the anonymous ``install_id`` alone is
    what per-install drift attribution needs.
    """
    return os.environ.get("DECIMALAI_INSTALL_LABEL", "").strip() or None


def get_install_identity(
    project_root: Optional[str] = None,
    *,
    label: Optional[str] = None,
    create: bool = True,
) -> Dict[str, Any]:
    """Load (or create) this checkout's install identity.

    Returns a dict with ``install_id``, ``install_label`` and ``created_at``.
    A pre-existing file wins (the id is stable across runs); a corrupt file is
    regenerated. With ``create=False`` a missing file yields an in-memory
    identity that is NOT written — used by ``--dry-run`` so a preview never
    leaves a footprint.
    """
    root = Path(project_root) if project_root else Path(find_project_root())
    state_dir = root / STATE_DIR
    path = state_dir / INSTALL_FILE

    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict) and data.get("install_id"):
            rewrite = False
            # Upgrade path. Older versions defaulted install_label to the machine
            # hostname, so a file written by one of those keeps shipping it long
            # after the default was removed. A stored label that still equals this
            # machine's hostname can only have come from that default, so drop it
            # and rewrite the file. Someone who deliberately labelled an install
            # after its host loses the label rather than the leak — they can set it
            # again with DECIMALAI_INSTALL_LABEL.
            if data.get("install_label") and data["install_label"] == _hostname():
                data["install_label"] = None
                rewrite = True
            if label and not data.get("install_label"):
                data["install_label"] = label
                rewrite = True
            if rewrite and create:
                try:
                    _atomic_write_json(path, data)
                    _ensure_gitignore(state_dir)
                except OSError:
                    pass
            return data

    data: Dict[str, Any] = {
        "install_id": str(uuid.uuid4()),
        "install_label": label or _default_label(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if create:
        try:
            _atomic_write_json(path, data)
            _ensure_gitignore(state_dir)
        except OSError:
            pass
    return data


def remember_left_alone(names: Dict[str, str], project_root: Optional[str] = None) -> None:
    """Keep which skills' newer copies a sync showed but did not write into the file.

    ``{skill name: hash of the file's text}`` when that text is an old copy nobody edited,
    ``""`` when it holds edits. Kept beside the install id because it is about the same thing:
    what this one checkout has, against what DecimalAI believes it has.
    """
    root = Path(project_root) if project_root else Path(find_project_root())
    path = root / STATE_DIR / INSTALL_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or (data.get("left_alone") or {}) == names:
            return
        data.pop("left_alone", None)
        if names:
            data["left_alone"] = names
        _atomic_write_json(path, data)
    except (OSError, ValueError):
        pass
