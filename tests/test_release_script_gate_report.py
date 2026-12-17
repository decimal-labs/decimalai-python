"""release.sh finds the live gate's report in either layout, then shows the verdict and asks.

SDK 0.30.0 (2026-12-17): the live gate passed and wrote
`reports/canary-<time>/gate/release-report.json`, then `scripts/release.sh` exited 1 with no
message, before it printed the verdict or reached the publish prompt. It looked the report up
with `ls -1dt <reports>/*/release-report.json <reports>/*/gate/release-report.json | head -1`
under `set -euo pipefail`. `ls` exits non-zero when either pattern matches no file, so the
pipeline failed and `set -e` ended the script. That happens whenever only one layout is
present. Platform stopped tracking its old reports on 2026-12-08, so a fresh checkout holds
only the layout its own run wrote. The same line also died (exit 141) once the list was long
enough to fill the pipe before `head` closed it. And with no report at all it never printed
its own "the gate wrote no release-report.json" error.

Each test runs the real script, copied into a temp folder, with stand-ins for the tools it
calls before the publish prompt. It types "no" at the prompt, so nothing is uploaded or
tagged, and the `twine` and `gh` stand-ins fail loudly if the script ever reaches them.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE_SH = ROOT / "scripts" / "release.sh"
VERSION = "9.9.9"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None,
                                reason="scripts/release.sh is a bash script")

# What release.sh calls before its publish prompt, as tiny sh scripts.
STUBS = {
    # PyPI has no such version (404); the backend's /health answers 200.
    "curl": 'for a in "$@"; do case "$a" in */health) printf 200; exit 0;; esac; done\n'
            "printf 404\n",
    # No local tag for this version, and HEAD is on a remote branch.
    "git": 'case "$1 $2" in "rev-parse -q") exit 1;; "branch -r") echo "  origin/main";; esac\n',
    "uv": "exit 0\n",    # build, and the built wheel's smoke test
    "uvx": "exit 0\n",   # twine check
    "make": "exit 0\n",  # the live gate; each test lays out the reports it would have written
    "python3": f'exec {shlex.quote(sys.executable)} "$@"\n',
    "twine": 'echo "twine ran: the test answered no at the prompt" >&2; exit 99\n',
    "gh": 'echo "gh ran: the test answered no at the prompt" >&2; exit 99\n',
}

GATE_SUBFOLDER = "canary-2026-12-16T175036Z/gate/release-report.json"  # release-gate-cleanroom
RUN_FOLDER = "2026-12-16T175036Z/release-report.json"                 # plain release-gate


def _setup(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """A copy of release.sh in a throwaway repo, an empty gate folder, and the env to run in."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(RELEASE_SH, repo / "scripts" / "release.sh")
    (repo / "pyproject.toml").write_text(f'version = "{VERSION}"\n', encoding="utf-8")

    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in STUBS.items():
        (stubs / name).write_text("#!/bin/sh\n" + body, encoding="utf-8")
        (stubs / name).chmod(0o755)

    gate = tmp_path / "gate"
    (gate / "release_gate" / "reports").mkdir(parents=True)

    env = {k: v for k, v in os.environ.items()
           if k not in {"SKIP_LIVE_LLM_GATE", "ALLOW_GATE_SKIPS", "RELEASE_GATE_PROVIDERS",
                        "DECIMAL_BACKEND_URL"}}
    env["PATH"] = f"{stubs}{os.pathsep}{env.get('PATH', '')}"
    env["DECIMAL_RELEASE_GATE_DIR"] = str(gate)
    return repo / "scripts" / "release.sh", gate, env


def _report(gate: Path, rel: str, verdict: str, age_s: float = 0) -> Path:
    path = gate / "release_gate" / "reports" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"verdict": verdict, "skipped_phases": []}), encoding="utf-8")
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def _release(script: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(script)], env=env, input="no\n",
                          capture_output=True, text=True, timeout=60)


def _reached_the_prompt(run: subprocess.CompletedProcess[str], report: Path) -> None:
    out = f"--- exit {run.returncode}\n--- stdout\n{run.stdout}\n--- stderr\n{run.stderr}"
    assert "gate verdict: pass" in run.stdout, out
    assert f"report: {report}" in run.stdout, out
    assert f"All gates green for decimalai {VERSION}." in run.stdout, out
    assert "Aborted — nothing released." in run.stdout, out  # the "no" typed at the prompt
    assert run.returncode == 1, out


@pytest.mark.parametrize("layout", [GATE_SUBFOLDER, RUN_FOLDER],
                         ids=["gate-subfolder-only", "run-folder-only"])
def test_a_passing_gate_reaches_the_prompt_with_only_one_layout(tmp_path, layout):
    script, gate, env = _setup(tmp_path)
    report = _report(gate, layout, "pass")
    _reached_the_prompt(_release(script, env), report)


@pytest.mark.parametrize("stale, fresh", [(RUN_FOLDER, GATE_SUBFOLDER),
                                          (GATE_SUBFOLDER, RUN_FOLDER)],
                         ids=["fresh-in-gate-subfolder", "fresh-in-run-folder"])
def test_the_newest_report_wins_whichever_layout_it_is_in(tmp_path, stale, fresh):
    """An older run left in the checkout must not stand in for the one just made."""
    script, gate, env = _setup(tmp_path)
    _report(gate, stale.replace("2026-12-16", "2026-12-01"), "fail", age_s=3600)
    report = _report(gate, fresh, "pass")
    _reached_the_prompt(_release(script, env), report)


def test_a_long_report_history_does_not_end_the_script(tmp_path):
    """1,000 old reports: the `ls | head -1` lookup died with SIGPIPE (exit 141) on these."""
    script, gate, env = _setup(tmp_path)
    for i in range(1000):
        _report(gate, f"2026-11-01T{i:06d}Z/release-report.json", "fail", age_s=7200)
    report = _report(gate, GATE_SUBFOLDER, "pass")
    _reached_the_prompt(_release(script, env), report)


def test_no_report_at_all_says_so(tmp_path):
    script, gate, env = _setup(tmp_path)
    run = _release(script, env)
    out = f"--- exit {run.returncode}\n--- stdout\n{run.stdout}\n--- stderr\n{run.stderr}"
    assert run.returncode == 1, out
    assert "ERROR: the gate wrote no release-report.json" in run.stderr, out
    assert "gate verdict" not in run.stdout, out
