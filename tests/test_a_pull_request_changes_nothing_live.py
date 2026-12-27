"""The step in a pull request describes the agent. It changes nothing on DecimalAI that the live agent uses.

The guide's step imports the app and builds the agent with ``DECIMALAI_MODE=manifest_only``, then calls
``flush_manifest_for_ci()``. An app that copies its skills to DecimalAI when it starts did so in that step too,
with the files of the pull request. So the live agent followed the new text of a skill, or had a new one, while
nobody had merged the change (until 2026-12-24).

Each way for an app to start is run as CI runs it: in a process of its own, in a git checkout, with a key. The
stand-in for DecimalAI notes every write.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SDK = Path(__file__).resolve().parents[1]
SKILL = "---\nname: refunds\ndescription: How we refund an order.\n---\n\n# Refunds\n\nCheck the window first, then refund.\n"

#: How an app starts, by the integration it needs -> (what the stand-in is asked to write in production, the code).
STARTS = {
    "agent_config": ("/api/v1/skills/sync", "import decimalai\ndecimalai.agent_config('support', fallback='You help.')"),
    "langchain, skill_dirs": ("/api/v1/skills/sync", """
from decimalai.langchain import instrument
instrument(agent_name='support', skill_dirs=['.agents/skills'])"""),
    "langchain, disk_sync": ("/api/v1/skills/sync", """
from decimalai.langchain import instrument
instrument(agent_name='support', disk_sync=True)"""),
    "langchain, skills loaded from disk": ("/api/v1/skills/sync", """
import decimalai
decimalai.init(langchain=True, agent_name='support', skill_authority='harness')"""),
    "langchain, evals": ("/api/v1/evaluators/register", """
from decimalai.evals import eval
from decimalai.langchain import instrument

@eval
def polite(trace):
    return True

instrument(agent_name='support', evals=[polite])"""),
    "openai agents, skill_dirs": ("/api/v1/skills/sync", """
from agents import Agent
from decimalai.openai_agents import instrument
instrument(agent=Agent(name='support', instructions='You help.'), skill_dirs=['.agents/skills'])"""),
    "openai agents, disk_sync": ("/api/v1/skills/sync", """
from agents import Agent
from decimalai.openai_agents import instrument
instrument(agent=Agent(name='support', instructions='You help.'), disk_sync=True)"""),
}
NEEDS = {"langchain": "langchain_core", "openai agents": "agents"}

#: What the guide's step does after it has built the agent, and what a program does at its end.
IN_A_PULL_REQUEST = """
decimalai.flush_manifest_for_ci(agent_name='support', tools=[], prompts={}, models={'default': {'model': 'gpt-4o'}})"""
IN_PRODUCTION = "\ndecimalai.flush()"


class DecimalAI(BaseHTTPRequestHandler):
    """Answers what an app asks as it starts, and notes what each key wrote."""

    wrote: dict = {}
    agents = {"support"}

    def log_message(self, *_):
        pass

    def _answer(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path.endswith("/prompt"):
            return self._answer({"agent_name": "support", "system_prompt": None, "version_number": None, "content_hash": None})
        self._answer({"/api/v1/auth/verify": {"api_key_valid": True, "workspace_id": "ws-1"},
                      "/api/v1/org": {"id": "org-1", "slug": "acme"}}.get(path, {"manifests": [], "skills": []}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        key = self.headers.get("Authorization", "").removeprefix("Bearer ") or self.headers.get("X-API-Key", "")
        self.wrote.setdefault(key, []).append((self.path.split("?")[0], body))
        names = [skill["name"] for skill in body.get("skills", [])] if isinstance(body, dict) else []
        self._answer({"manifest_id": "version-1", "action": "created", "status": "ok", "added": names, "failures": [],
                      "actions": [{"name": name, "action": "created", "new_version_number": 1} for name in names]})

    do_PUT = do_PATCH = do_DELETE = do_POST


@pytest.fixture(scope="module")
def started(tmp_path_factory):
    """Every way to start, in a pull request's step and in production: {(way, mode): (what it wrote, its folder, what it said)}."""
    import importlib.util

    server = ThreadingHTTPServer(("127.0.0.1", 0), DecimalAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    DecimalAI.wrote = {}
    everything = tmp_path_factory.mktemp("repos")

    def start(which):
        way, mode = which
        here = everything / f"{way} {mode}".strip()
        for name, text in {".agents/skills/refunds/SKILL.md": SKILL, ".decimal/skills.toml": '[authored]\nskills = ["refunds"]\n',
                           "app.py": STARTS[way][1].strip() + "\nimport decimalai" + (IN_A_PULL_REQUEST if mode else IN_PRODUCTION)}.items():
            (here / name).parent.mkdir(parents=True, exist_ok=True)
            (here / name).write_text(text)
        (here / ".git").mkdir()
        key = f"dai_sk_{way}_{mode}".replace(" ", "-").replace(",", "")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DECIMAL", "GITHUB", "PYTHON"))}
        ran = subprocess.run(
            [sys.executable, "-W", "ignore", "app.py"], cwd=here, capture_output=True, text=True, timeout=120,
            env={**env, "PYTHONPATH": str(SDK), "HOME": str(here), "DECIMAL_API_KEY": key, "DECIMALAI_MODE": mode,
                 "DECIMAL_BASE_URL": f"http://127.0.0.1:{server.server_port}"})
        assert ran.returncode == 0, f"{way}: {ran.stderr[-1500:]}"
        return which, (DecimalAI.wrote.get(key, []), here, ran.stderr)

    ways = [way for way in STARTS if importlib.util.find_spec(NEEDS.get(way.split(",")[0], "decimalai"))]
    with ThreadPoolExecutor(6) as pool:
        yield dict(pool.map(start, [(way, mode) for way in ways for mode in ("", "manifest_only")]))
    server.shutdown()


def _written(started, way, mode):
    if (way, mode) not in started:
        pytest.skip(f"{NEEDS[way.split(',')[0]]} isn't installed here")
    return [path for path, _ in started[way, mode][0]]


@pytest.mark.parametrize("way", STARTS)
def test_the_step_in_a_pull_request_registers_the_version_and_writes_nothing_else(started, way):
    assert STARTS[way][0] in _written(started, way, ""), "this way does write when the app starts in production"
    assert set(_written(started, way, "manifest_only")) == {"/api/v1/manifests"}


def test_the_project_is_connected_by_a_run_of_the_agent_not_by_that_step(started):
    (_, production, _), (_, step, said) = started["agent_config", ""], started["agent_config", "manifest_only"]
    assert (production / ".decimal/link.toml").exists()
    assert not (step / ".decimal/link.toml").exists()
    assert ("agent 'support' doesn't get the skills .decimal/skills.toml lists (refunds) from this step: what it checks "
            "isn't merged yet. A run of the agent in this repository copies them; then commit .decimal/link.toml.") in said
    assert "connected agent" not in said


# ── a version registered by hand ──────────────────────────────────────────────


@pytest.mark.parametrize("mode, contract", [("manifest_only", (False, None)), ("", (True, "closed"))])
def test_the_step_in_a_pull_request_makes_no_contract(monkeypatch, mode, contract):
    """What production's runs are held to is what the code that runs says, not what an open pull request says."""
    import decimalai
    import decimalai._config as cfg

    sent = []

    class Client:
        def register_manifest(self, snapshot):
            sent.append(snapshot)
            return {"manifest_id": "version-1"}

    monkeypatch.setattr(cfg, "_config", cfg.DecimalConfig(api_key="dai_sk_test", manifest_only=bool(mode)))
    monkeypatch.setattr(cfg, "_client", Client())
    monkeypatch.setattr(cfg, "_declared", {})
    assert decimalai.register_manifest("support", tools=[{"name": "refund"}])["manifest_id"] == "version-1"
    assert [(version.is_closed_world, version.contract_mode) for version in sent] == [contract]
    assert cfg.declared("support")["tools"] == [{"name": "refund"}], "the step still reads what the app declared"
