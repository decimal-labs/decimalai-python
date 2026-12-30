"""The line a run leaves in the terminal: which skill it used, and where to see the run.

A skill that works leaves no sign of its own. Until 0.32 the first runs printed the model's answer and nothing
else, so somebody trying a skill could not tell that it had been opened, nor find the run (2026-12-30).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import httpx
import pytest

import decimalai
import decimalai._config as cfg
import decimalai._keyless as keyless
import decimalai._run_line as run_line
from decimalai._client import DecimalAIClient, DecimalAPIError
from decimalai.schema.common import SourceType
from decimalai.schema.trace import RunTrace
from tests.test_keyless import FALLBACK, MESSAGE, add, own, world  # noqa: F401 - world is a fixture

HASH = "a" * 64


class Terminal:
    """What a person sees: stderr, as a terminal."""

    def __init__(self) -> None:
        self.text = ""

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.text += text
        return len(text)

    def flush(self) -> None:
        pass

    @property
    def lines(self) -> List[str]:
        """The run lines, without what else the library says."""
        return [line for line in self.text.splitlines() if " used " in line or " ran. " in line]


def read_on(screen: Any, monkeypatch: Any) -> None:
    """Make ``screen`` the library's stderr. (pytest puts its own back on `sys` when a test starts.)"""
    seen = SimpleNamespace(stderr=screen, modules=sys.modules)
    monkeypatch.setattr(run_line, "sys", seen)
    monkeypatch.setattr(keyless, "sys", seen)


@pytest.fixture(autouse=True)
def terminal(monkeypatch) -> Terminal:
    screen = Terminal()
    read_on(screen, monkeypatch)
    monkeypatch.setattr(run_line, "_automated", lambda: False)
    monkeypatch.delenv(run_line.SWITCH, raising=False)
    for name in ("DECIMAL_APP_URL", "DECIMALAI_APP_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cfg._sender, "_abandoned", False)
    run_line._reset()
    yield screen
    run_line._reset()


# ── with a key ───────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch) -> DecimalAIClient:
    """The library's own client, with DecimalAI's answers made up: ``client.refuses`` turns runs away."""
    here = DecimalAIClient(api_key="dai_sk_test", base_url="https://api.decimal.ai")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/auth/verify":
            return httpx.Response(200, json={"api_key_valid": True, "workspace_id": "ws-7"})
        if here.refuses:
            return httpx.Response(400, json={"detail": "refused"})
        return httpx.Response(200, json={"status": "ok", "id": json.loads(request.content)["id"]})

    here.refuses = False
    here._http = httpx.Client(base_url=here.base_url, transport=httpx.MockTransport(answer))
    return here


def run_of(*skills: str, **more: Any) -> RunTrace:
    return RunTrace(agent_name="support", skills_loaded_by_agent=list(skills), skills_delivered_versions=[
        {"name": name, "hash": HASH} for name in skills], **more)


def test_a_run_that_used_a_skill_names_it_and_links_to_the_run(client, terminal):
    run_line.note_version("refund-policy", HASH, 6)
    run_line.note_workspace("dai_sk_test", "ws-7")
    run = run_of("refund-policy")
    client.ingest_trace(run)
    assert terminal.text == ("decimalai: support used refund-policy v6. See the run: "
                             f"https://app.decimal.ai/traces/{run.id}?workspace=ws-7\n")


def test_only_the_first_run_without_a_skill_gets_a_line(client, terminal):
    first = run_of()
    for run in (first, run_of(), run_of("refund-policy"), run_of()):
        client.ingest_trace(run)
    ran, used = terminal.lines
    assert ran == f"decimalai: support ran. See the run: https://app.decimal.ai/traces/{first.id}"
    assert used.startswith("decimalai: support used refund-policy. See the run: ")


def test_a_run_that_was_not_stored_is_never_linked(client, terminal):
    client.refuses = True
    with pytest.raises(DecimalAPIError):
        client.ingest_trace(run_of("refund-policy"))
    assert terminal.text == ""
    client.refuses = False
    client.ingest_trace(run_of())
    assert len(terminal.lines) == 1, "the first run that is stored is the first one"


def test_what_the_agent_was_only_offered_is_not_what_it_used(client, terminal):
    client.ingest_trace(run_of())
    client.ingest_trace(RunTrace(agent_name="support", skills_offered_in_prompt=["refund-policy"],
                                 skills_delivered=["refund-policy"]))
    assert len(terminal.lines) == 1


def test_a_run_nobody_waits_to_see_has_no_line(client, terminal):
    for source in (SourceType.EVALUATION, SourceType.TEST, SourceType.REPLAYED):
        client.ingest_trace(run_of("refund-policy", source_type=source))
    assert terminal.text == ""


def test_several_skills_share_the_line(client, terminal):
    run_line.note_version("a", HASH, 1)
    client.ingest_trace(run_of("a", "b"))
    client.ingest_trace(run_of("a", "b", "c", "d", "e"))
    assert "used a v1 and b. " in terminal.lines[0]
    assert "used a v1, b, c and 2 more. " in terminal.lines[1]


def test_a_run_that_read_two_versions_names_neither(client, terminal):
    run_line.note_version("a", HASH, 1)
    run_line.note_version("a", "b" * 64, 2)
    run = run_of("a")
    run.skills_delivered_versions.append({"name": "a", "hash": "b" * 64})
    client.ingest_trace(run)
    assert "used a. " in terminal.text


def test_the_version_of_a_skill_read_from_the_projects_folder(world, client, terminal):  # noqa: F811
    """Claude's own loader reads .agents/skills: the lock knows the number, DecimalAI is never asked."""
    from tests.test_keyless import lock_entry

    add("acme/refund-policy@2")
    entry = lock_entry(world, "acme/refund-policy")
    run = RunTrace(agent_name="support", skills_loaded_by_agent=["acme/refund-policy"], skills_delivered_versions=[
        {"name": "acme/refund-policy", "hash": HASH, "skill_id": entry["skill_id"], "version_id": entry["version_id"]}])
    client.ingest_trace(run)
    assert "used acme/refund-policy v2. " in terminal.text


def test_the_text_of_a_skill_gives_its_version(client, terminal, monkeypatch):
    from decimalai.skill_router import SkillRouter

    router = SkillRouter(api_key="dai_sk_test", base_url="https://api.decimal.ai")
    monkeypatch.setattr(router, "_request", lambda *a, **k: {
        "name": "refund-policy", "body": "Refund within 30 days.", "content_hash": HASH, "version": 6})
    assert router.load_skill("refund-policy").startswith("## Skill:")
    client.ingest_trace(run_of("refund-policy"))
    assert "used refund-policy v6. " in terminal.text


def test_a_name_cannot_write_to_the_terminal(client, terminal):
    client.ingest_trace(run_of("pol\x1b[2Jicy\u202e\nx"))
    assert "used pol[2Jicyx. See the run" in terminal.text
    assert "\x1b" not in terminal.text and "\u202e" not in terminal.text


# ── the workspace a link opens in ────────────────────────────────────────────


def _background() -> List[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "decimalai-run-line"]


def test_a_program_that_only_has_the_key_learns_its_workspace_beside_the_run(client, terminal):
    """Setting DECIMAL_API_KEY never checks the key, and somebody in two teams opens the wrong one."""
    run_line.learn_workspace(client)
    for thread in _background():
        thread.join(5)
    client.ingest_trace(run_of("refund-policy"))
    assert terminal.text.endswith("?workspace=ws-7\n")
    run_line.learn_workspace(client)
    assert _background() == [], "asked once"


def test_a_slow_answer_keeps_nobody_waiting(client, terminal, monkeypatch):
    answers = threading.Event()
    monkeypatch.setattr(client, "_request_with_retry", lambda *a, **k: answers.wait(30))
    run_line.learn_workspace(client)
    (asking,) = _background()
    assert asking.daemon, "the process can end while it asks"
    monkeypatch.undo()
    answers.set()
    asking.join(5)


def test_init_learns_it_when_it_checks_the_key(monkeypatch):
    import io
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(
        json.dumps({"api_key_valid": True, "workspace_id": "ws-9"}).encode()))
    assert decimalai._verify_backend_at_init(base_url="https://api.decimal.ai", api_key="dai_sk_two", timeout=1)
    assert run_line._workspaces["dai_sk_two"] == "ws-9"


# ── without a key ────────────────────────────────────────────────────────────


def test_without_a_key_the_line_comes_when_the_next_run_starts(world, terminal):  # noqa: F811
    add("acme/refund-policy@2")
    own(world)
    support = decimalai.agent_config("order-support", fallback=FALLBACK)
    first = support.run(MESSAGE)
    first.load_skill("acme/refund-policy")
    first.load_skill("refund-tone")
    assert terminal.lines == [], "the run is not over"
    second = support.run(MESSAGE)
    (line,) = terminal.lines
    assert line.startswith("decimalai: order-support used acme/refund-policy v2 and refund-tone. Record your runs: ")
    assert line.endswith("/sign-up?utm_source=sdk")
    first.load_skill("acme/refund-policy")   # a run is named once
    assert second.system
    support.run(MESSAGE)
    assert len(terminal.lines) == 1, "a run that opened no skill has no line"


def test_the_sign_up_link_is_the_apps(world, terminal, monkeypatch):  # noqa: F811
    run_line.skill_opened("run-1", "support", "refund-policy", 6, "https://api.decimal.ai")
    run_line.run_started("run-2")
    assert terminal.text == ("decimalai: support used refund-policy v6. Record your runs: "
                             "https://app.decimal.ai/sign-up?utm_source=sdk\n")


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
@pytest.mark.parametrize("env, expected", [
    ({}, ["The answer.", "decimalai: my-agent used refund-tone. Record your runs: "
                         "https://app.decimal.ai/sign-up?utm_source=sdk"]),
    ({run_line.SWITCH: "0"}, ["The answer."]),
    ({"CI": "true"}, ["The answer."]),
])
def test_a_program_that_ends_after_one_run_shows_it_below_the_answer(tmp_path, env, expected):
    import pty

    folder = tmp_path / ".agents/skills/refund-tone"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: refund-tone\ndescription: How we write.\n---\n\n"
                                     "Say sorry first, then what happens next.\n")
    (tmp_path / "main.py").write_text(textwrap.dedent("""\
        import decimalai
        from decimalai import _authored
        from decimalai.skillpkg.project import Project
        _authored.add(Project.at("."), "refund-tone")
        run = decimalai.agent_config("my-agent").run("Where is my refund?")
        run.load_skill("refund-tone")
        print("The answer.", flush=True)
        """))
    clean = {name: value for name, value in os.environ.items()
             if name not in ("CI", run_line.SWITCH) and not name.startswith("DECIMAL")}
    ours, theirs = pty.openpty()
    program = subprocess.Popen([sys.executable, "main.py"], cwd=tmp_path, stdout=theirs, stderr=theirs, env={
        **clean, "PYTHONPATH": str(Path(decimalai.__file__).parents[1]), "DECIMAL_BASE_URL": "https://api.decimal.ai", **env})
    os.close(theirs)
    said = b""
    while True:
        try:
            chunk = os.read(ours, 4096)
        except OSError:   # Linux: the program ended
            break
        if not chunk:
            break
        said += chunk
    os.close(ours)
    assert program.wait(30) == 0
    lines = said.decode().splitlines()
    assert "runs keyless" in lines[0] and lines[1:] == expected


# ── when there is nobody to read it ──────────────────────────────────────────


@pytest.mark.parametrize("off", ["the switch", "CI", "a notebook or pytest", "no terminal", "no stderr"])
def test_nothing_is_printed_or_asked(client, terminal, monkeypatch, off):
    if off == "the switch":
        monkeypatch.setenv(run_line.SWITCH, "off")
    elif off == "CI":
        monkeypatch.setenv("CI", "true")
    elif off == "a notebook or pytest":
        monkeypatch.undo()   # this is pytest
        read_on(terminal, monkeypatch)
    elif off == "no terminal":
        monkeypatch.setattr(terminal, "isatty", lambda: False, raising=False)
    else:
        read_on(None, monkeypatch)
    client.ingest_trace(run_of("refund-policy"))
    run_line.skill_opened("run-1", "support", "refund-policy", 6, "https://api.decimal.ai")
    run_line.run_started("run-2")
    run_line.learn_workspace(client)
    assert terminal.text == "" and _background() == []


def test_nothing_is_written_once_the_process_gave_up_on_its_runs(client, terminal, monkeypatch):
    monkeypatch.setattr(cfg._sender, "_abandoned", True)
    client.ingest_trace(run_of("refund-policy"))
    assert terminal.text == ""


def test_a_terminal_that_breaks_costs_nothing(client, monkeypatch):
    def broken(*_: Any) -> None:
        raise ValueError("I/O operation on closed file")

    for method in ("write", "isatty"):
        screen = Terminal()
        monkeypatch.setattr(screen, method, broken, raising=False)
        read_on(screen, monkeypatch)
        assert client.ingest_trace(run_of("refund-policy"))["status"] == "ok"
        run_line.skill_opened(method, "support", "refund-policy", 6, "https://api.decimal.ai")
        run_line.run_started("run-2")
        run_line.learn_workspace(client)
