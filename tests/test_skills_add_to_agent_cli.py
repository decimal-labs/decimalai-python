"""``decimalai skills add`` / ``remove``: one command for the project's list and the agent's.

Before a project is connected to DecimalAI, ``add`` puts a skill on the project's list in
``.decimal/skills.toml``: a registry skill (the package manager installs it) or a skill
you wrote in ``.agents/skills`` (listed under ``[authored]``). Once the project is
connected (``.decimal/link.toml``), an agent's skills live on DecimalAI and ``add`` puts
the skill on the agent there: a registry skill is assigned, a skill you wrote is uploaded
and added. The project's file does not change then, and ``link.toml`` records what was
given, so the agent's runs do not name it as missing.
"""

from __future__ import annotations

import socket

import pytest
from click.testing import CliRunner

from decimalai import _authored, _keyless
from decimalai.cli.main import cli
from decimalai.skill_router import SkillRouter
from decimalai.skillpkg.project import Project
from tests.fakes.fake_registry import OWNER_KEY, OWNER_ORG, FakeRegistry

TONE = ("---\nname: refund-tone\ndescription: How Acme words a refund reply.\n---\n\n"
        "# Refund tone\n\nApologize once, state the refund, give the date it lands.\n")
LINK = ('base_url = "{url}"\norg_id = "org-1"\norg_slug = "acme"\nagents = [{agents}]\n')


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("DECIMAL_API_KEY", "DECIMALAI_API_KEY", "DECIMALAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    tone = tmp_path / ".agents" / "skills" / "refund-tone"
    tone.mkdir(parents=True)
    (tone / "SKILL.md").write_text(TONE, encoding="utf-8")
    return Project.at(tmp_path)


@pytest.fixture
def registry(monkeypatch):
    reg = FakeRegistry()
    reg.add_skill("acme/order-tracking", versions=2, description="Track a parcel.")
    reg.add_skill("risky/refund-shortcut", band="caution", description="Refund anything.")
    with reg.serve() as url:
        real = socket.socket.connect

        def connect(sock, address):
            if not (isinstance(address, tuple) and address[0] == "127.0.0.1"):
                raise OSError(f"test: no network to {address!r}")
            return real(sock, address)

        monkeypatch.setattr(socket.socket, "connect", connect)
        reg.url = url
        yield reg


@pytest.fixture
def platform(monkeypatch):
    """What the SkillRouter asked the platform: assignments and syncs. Names in
    ``asked["deleted"]`` are synced but left off the agent, as a deleted skill is."""
    asked = {"assigned": [], "synced": [], "deleted": set()}

    def request(self, method, path, json=None, params=None, **kwargs):
        body = json
        if (method, path) == ("POST", "/api/v1/skills/sync"):
            asked["synced"].append(body)
            names = [s["name"] for s in body["skills"]]
            return {"status": "ok", "created": len(names), "failures": [],
                    "actions": [{"name": n, "action": "created", "new_version_number": 1} for n in names],
                    "added_to_agent": body.get("agent_name"),
                    "added": [n for n in names if n not in asked["deleted"]], "kept_off": []}
        assert method == "POST" and "/skills/" in path, (method, path)
        asked["assigned"].append((path, dict(params or {})))
        return {"status": "ok", "action": "assigned"}

    monkeypatch.setattr(SkillRouter, "_request", request)
    return asked


def run(*args, key=None, url=None):
    argv = ["skills", *args]
    if key:
        argv += ["--api-key", key]
    if url:
        argv += ["--base-url", url]
    return CliRunner().invoke(cli, argv, catch_exceptions=False)


def connect(project, url="https://ws.test", agents=("order-support",)):
    project.state_dir.mkdir(exist_ok=True)
    (project.state_dir / "link.toml").write_text(
        LINK.format(url=url, agents=", ".join(f'"{a}"' for a in agents)))


def manifest(project) -> str:
    return project.manifest_path.read_text() if project.manifest_path.exists() else ""


# ── before the project is connected ───────────────────────────────────────────


def test_a_skill_you_wrote_is_listed_for_the_projects_agents(project):
    result = run("add", "refund-tone")
    assert result.exit_code == 0, result.output
    assert "listed refund-tone (a skill you wrote) under [authored] in .decimal/skills.toml" in result.output
    assert _authored.listed(project) == ["refund-tone"]
    assert _authored.managed(project) == {}, "nothing was installed"
    again = run("add", "refund-tone")
    assert "refund-tone is already listed" in again.output


def test_a_skill_you_wrote_can_be_loaded_as_soon_as_it_is_added(project):
    """The command showed a tick, then `sandbox_skills()`, `deepagents.skills()` and the other
    loaders stopped until `decimalai skills install` had written the lock they look for."""
    import decimalai

    assert run("add", "refund-tone").exit_code == 0
    assert (decimalai.skills_dir() / "refund-tone" / "SKILL.md").is_file()
    before = {p: p.read_bytes() for p in project.directory.rglob("*") if p.is_file()}
    assert run("install").exit_code == 0
    assert {p: p.read_bytes() for p in project.directory.rglob("*") if p.is_file()} == before


def test_a_skill_you_wrote_in_a_linked_folder_is_listed(project):
    """`.agents/skills` as a link to a coding tool's own folder. agent_config() reads it; a loader never does."""
    skills = project.directory / ".agents" / "skills"
    (project.directory / ".claude").mkdir()
    skills.rename(project.directory / ".claude" / "skills")
    skills.symlink_to("../.claude/skills")
    result = run("add", "refund-tone")
    assert (result.exit_code, _authored.listed(project)) == (0, ["refund-tone"]), result.output
    assert "the other loaders may not" in result.output and "`.agents/skills` is a symlink" in result.output


def test_only_recording_a_skill_you_wrote_writes_no_lock(project):
    assert run("add", "refund-tone", "--no-install").exit_code == 0
    assert not project.lock_path.exists()


def test_adding_a_skill_you_wrote_downloads_none_of_the_others(project, registry):
    assert run("add", "acme/order-tracking", "--no-install", url=registry.url).exit_code == 0
    asked = len(registry.requests)
    result = run("add", "refund-tone")
    assert result.exit_code == 0, result.output
    assert "run `decimalai skills install`" in result.output
    assert len(registry.requests) == asked and not project.lock_path.exists()


def test_remove_takes_a_skill_you_wrote_off_the_list_and_keeps_its_folder(project):
    run("add", "refund-tone")
    result = run("remove", "refund-tone")
    assert result.exit_code == 0, result.output
    assert "took refund-tone off the list" in result.output
    assert _authored.listed(project) == []
    assert (project.skills_root / "refund-tone" / "SKILL.md").is_file()


def test_a_registry_skill_is_installed_on_the_projects_list(project, registry):
    result = run("add", "acme/order-tracking", url=registry.url)
    assert result.exit_code == 0, result.output
    assert '"acme/order-tracking" = "latest"' in manifest(project)


# ── once the project is connected ─────────────────────────────────────────────


def test_a_registry_skill_goes_on_the_connected_agent_not_the_file(project, registry, platform):
    connect(project, url=registry.url)
    result = run("add", "acme/order-tracking", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    skill = next(s for s in registry.skills if s.name == "acme/order-tracking")
    assert platform["assigned"] == [(f"/api/v1/agents/order-support/skills/{skill.skill_id}",
                                     {"pin_version_id": None})]
    assert "added acme/order-tracking to agent 'order-support' on DecimalAI (v2, following the latest)" \
        in result.output
    assert ".decimal/skills.toml is unchanged: agent 'order-support' gets its skills from DecimalAI" \
        in result.output
    assert manifest(project) == "" and not (project.skills_root / "acme-order-tracking").exists()
    assert _keyless.read_link(project)["assigned"]["order-support"] == {"acme/order-tracking": "latest"}


def test_a_pinned_registry_skill_is_assigned_at_that_version(project, registry, platform):
    connect(project, url=registry.url)
    result = run("add", "acme/order-tracking@1", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    skill = next(s for s in registry.skills if s.name == "acme/order-tracking")
    (path, params), = platform["assigned"]
    assert params["pin_version_id"] == skill.versions[0].version_id
    assert "(pinned to v1)" in result.output
    assert _keyless.read_link(project)["assigned"]["order-support"] == {"acme/order-tracking": "1"}


def test_a_skill_you_wrote_is_uploaded_and_added_to_the_connected_agent(project, platform):
    connect(project)
    result = run("add", "refund-tone", key="dai_sk_test")
    assert result.exit_code == 0, result.output
    (sync,) = platform["synced"]
    assert [s["name"] for s in sync["skills"]] == ["refund-tone"]
    assert (sync["agent_name"], sync["add_to_agent"], sync["conflict_policy"]) == (
        "order-support", "all", "remote_wins_on_conflict")
    assert "uploaded refund-tone to your organization (not published) and added it to agent " \
           "'order-support' on DecimalAI" in result.output
    link = _keyless.read_link(project)
    assert link["assigned"]["order-support"] == {"refund-tone": "authored"}
    assert link["uploaded"] == {"refund-tone": _authored.body_hash(project, "refund-tone")}
    assert manifest(project) == "", "the project's list is not where the agent's skills live now"


def test_a_skill_you_wrote_that_decimalai_keeps_off_the_agent_is_an_error(project, platform):
    connect(project)
    platform["deleted"].add("refund-tone")
    result = run("add", "refund-tone", key="dai_sk_test")
    assert result.exit_code == 1
    assert "refund-tone was uploaded, but DecimalAI did not add it to agent 'order-support'" \
        in result.output
    assert "To start it again, create a skill with this name on DecimalAI" in result.output, \
        "a deleted skill can't be restored: there is no such button"
    assert "assigned" not in (_keyless.read_link(project) or {}), "nothing recorded as given"


def test_without_a_key_a_connected_project_says_where_the_skills_live(project):
    connect(project)
    result = run("add", "refund-tone")
    assert result.exit_code == 2
    assert "agent 'order-support' gets its skills from DecimalAI" in result.output
    assert "set DECIMAL_API_KEY to add a skill to it" in result.output
    assert manifest(project) == ""


def test_a_project_connected_for_several_agents_asks_which(project, platform):
    connect(project, agents=("billing", "order-support"))
    result = run("add", "refund-tone", key="dai_sk_test")
    assert result.exit_code == 2
    assert "connected to DecimalAI for agents billing, order-support" in result.output
    assert "--to-agent" in result.output
    chosen = run("add", "refund-tone", "--to-agent", "billing", key="dai_sk_test")
    assert chosen.exit_code == 0, chosen.output
    assert platform["synced"][0]["agent_name"] == "billing"


def test_to_agent_names_an_agent_in_a_project_that_is_not_connected(project, registry, platform):
    result = run("add", "acme/order-tracking", "--to-agent", "support", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    assert platform["assigned"][0][0].startswith("/api/v1/agents/support/skills/")
    assert not (project.state_dir / "link.toml").exists(), "connecting is agent_config()'s job"
    assert manifest(project) == ""


def test_a_skill_whose_review_is_not_clean_needs_yes(project, registry, platform):
    connect(project, url=registry.url)
    refused = run("add", "risky/refund-shortcut", key=OWNER_KEY, url=registry.url)
    assert refused.exit_code == 7 and "pass --yes" in refused.output, "the trust gate's exit code"
    assert platform["assigned"] == []
    accepted = run("add", "risky/refund-shortcut", "--yes", key=OWNER_KEY, url=registry.url)
    assert accepted.exit_code == 0, accepted.output
    assert len(platform["assigned"]) == 1


def off_the_agent(agent, app="https://ws.test"):
    return (f'open {app}/agents/{agent}#skills, choose "Remove from this agent" in the skill\'s ⋯ menu, then '
            '"Review & apply"')


def test_remove_in_a_connected_project_says_the_agents_keep_the_skill(project):
    run("add", "refund-tone")
    connect(project)
    result = run("remove", "refund-tone")
    assert result.exit_code == 0, result.output
    assert f"agent order-support keeps it on DecimalAI. To take it off: {off_the_agent('order-support')}" in result.output


@pytest.mark.parametrize("skill, asked", [("refund-tone", "refund-tone"), ("acme/order-tracking", "acme/order-tracking"),
                                          ("acme/order-tracking", "order-tracking")])
def test_remove_says_where_to_take_off_a_skill_that_add_put_on_the_agent(project, registry, platform, skill, asked):
    """`add` had put it on the agent, and `remove` ended with "is not in .decimal/skills.toml" and nothing more."""
    connect(project, url="https://api.decimal.ai", agents=("order-support", "billing desk"))
    assert run("add", skill, "--to-agent", "billing desk", key=OWNER_KEY, url=registry.url).exit_code == 0
    result = run("remove", asked)
    assert result.exit_code == 7 and "is not in `.decimal/skills.toml`" in result.output, "as it was, for a script"
    assert result.output.endswith(f"  • agent billing desk has it on DecimalAI. To take it off: "
                                  f"{off_the_agent('billing%20desk', 'https://app.decimal.ai')}\n")


def test_remove_says_where_an_agents_other_skills_are(project):
    """Added in the app, or with --to-agent from elsewhere: this project has no record of it."""
    connect(project, agents=("order-support", "billing"))
    result = run("remove", "house-style")
    assert result.exit_code == 7
    assert ("  • this project's agents get their skills from DecimalAI. To take one off agent billing: "
            f"{off_the_agent('billing')}\n") in result.output
    assert f"To take one off agent order-support: {off_the_agent('order-support')}\n" in result.output


def test_remove_in_a_project_that_is_not_connected_names_no_agent(project):
    result = run("remove", "house-style")
    assert result.exit_code == 7 and "agent" not in result.output.replace(".agents", "")


# ── a skill too long for any run to load ──────────────────────────────────────

LONG = "# Refund rules\n\n" + "Refund within 30 days of delivery. " * 720   # 25,216 characters


def long_skill(registry, name="acme/refund-rules", **more):
    """A long second version of a skill whose first was short."""
    skill = registry.add_skill(name, description="When to refund.", **more)
    registry.add_version(skill, LONG)
    return skill


def write(project, body):
    (project.skills_root / "refund-tone" / "SKILL.md").write_text(TONE.split("# Refund tone")[0] + body, encoding="utf-8")


def warned(result, name):
    """What the command said of the skill's length, before the line that says it was added."""
    assert result.exit_code == 0, "it is added all the same, and a script goes on"
    first, *rest = [line for line in result.output.splitlines() if line.strip()]
    if "too long" not in result.output:
        return None
    assert first.startswith(f"  ⚠ {name} is too long to load: its instructions are 25,2") and rest
    assert "characters, and a run loads 24,000 at most. The model sees it listed and can't get its text." in first
    assert "too long" not in "".join(rest)
    return first.split("can't get its text. ")[1]


@pytest.mark.parametrize("where", ["on the project's list", "on the agent"])
def test_a_skill_you_wrote_that_no_run_can_load_is_said_to_be(project, platform, where):
    """It was added without a word. The model was offered it, asked for it, and was refused every time."""
    if where == "on the agent":
        connect(project)
    assert warned(run("add", "refund-tone", key="dai_sk_test"), "refund-tone") is None
    write(project, LONG)
    fix = warned(run("add", "refund-tone", key="dai_sk_test"), "refund-tone")
    assert fix == "Make it shorter, or split it in two."


@pytest.mark.parametrize("public", [True, False], ids=["public", "your organization's"])
@pytest.mark.parametrize("where", ["on the project's list", "on the agent"])
def test_a_registry_skill_that_no_run_can_load_is_said_to_be(project, registry, platform, where, public):
    long_skill(registry, public=public, org=OWNER_ORG)
    if where == "on the agent":
        connect(project, url=registry.url)
    fix = warned(run("add", "acme/refund-rules", key=OWNER_KEY, url=registry.url), "acme/refund-rules")
    assert fix == ("Make it shorter, or split it in two." if where == "on the agent" else
                   "To use it, shorten a copy of your own (Make a copy, on its page).")


def test_the_length_is_of_the_version_that_is_added(project, registry, platform):
    long_skill(registry)
    connect(project, url=registry.url)
    assert warned(run("add", "acme/refund-rules@1", key=OWNER_KEY, url=registry.url), "acme/refund-rules") is None
    fix = warned(run("add", "acme/refund-rules", key=OWNER_KEY, url=registry.url), "acme/refund-rules")
    assert fix == "To use it, shorten a copy of your own (Make a copy, on its page).", "someone else's skill"
    assert all("/bundle" not in r.path for r in registry.requests), "nothing was downloaded to find out"


def test_a_length_that_decimalai_does_not_say_stops_nothing(project, registry, platform):
    long_skill(registry)
    connect(project, url=registry.url)
    registry.fault("other", 503, 503)
    result = run("add", "acme/refund-rules", key=OWNER_KEY, url=registry.url)
    assert warned(result, "acme/refund-rules") is None and len(platform["assigned"]) == 1


def test_a_long_skill_for_coding_tools_is_fine(project, registry, platform):
    """They read the file whole."""
    long_skill(registry)
    connect(project, url=registry.url)
    assert warned(run("add", "acme/refund-rules", "--files", key=OWNER_KEY, url=registry.url), "acme/refund-rules") is None


# ── --files: the skill's files, in a connected project too ────────────────────
#
# Claude Code, Cursor, Codex and Copilot read .agents/skills, and a team's private skill
# reaches that folder only with its API key. In a connected project `add` used to write
# no files at all, which left those tools one way in: an undocumented Python call.


def connect_recorded(project, url="https://ws.test", agents=("order-support",)):
    """A link as 0.25 and later write it: a record, empty here, of what each agent was given."""
    connect(project, url=url, agents=agents)
    with open(project.state_dir / "link.toml", "a", encoding="utf-8") as fh:
        for agent in agents:
            fh.write(f'\n[assigned."{agent}"]\n')


def test_files_writes_a_private_skill_into_a_connected_project_and_changes_no_agent(
        project, registry, platform):
    house = registry.add_skill("acme/house-style", org=OWNER_ORG, public=False,
                               description="How Acme writes to customers.")
    connect_recorded(project, url=registry.url)
    result = run("add", "acme/house-style", "--files", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    assert (project.skills_root / "acme-house-style" / "SKILL.md").is_file()
    assert '"acme/house-style" = "latest"' in manifest(project)
    assert house.skill_id in (project.state_dir / "skills.lock").read_text()
    assert "added acme/house-style v1 as .agents/skills/acme-house-style" in result.output
    assert platform["assigned"] == [] and platform["synced"] == [], "no agent was changed"
    link = _keyless.read_link(project)
    assert link["assigned"] == {"order-support": {}}, "nor recorded as given anything"
    assert ("agent 'order-support' on DecimalAI is unchanged (this project is connected: "
            ".decimal/link.toml). To add the skill to it too: decimalai skills add "
            "acme/house-style --to-agent order-support") in result.output
    assert "claude --plugin-dir" in result.output
    assert "agent_config(" not in result.output, "a connected agent's skills come from DecimalAI"


def test_files_records_the_skill_in_the_link_as_one_for_coding_tools(project, registry, platform):
    """So the agent's starts don't ask for it: the project lists it, and no agent was given it."""
    connect_recorded(project, url=registry.url)
    result = run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    link = _keyless.read_link(project)
    assert link["files_only"] == {"acme/order-tracking": True}
    assert (link["agents"], link["assigned"]) == (["order-support"], {"order-support": {}})
    assert ("Commit .decimal/skills.toml, .decimal/skills.lock, .decimal/link.toml and .agents/"
            in result.output), "teammates' agents ask for it until link.toml is committed"


def test_files_with_to_agent_records_it_too_so_the_other_agents_are_not_asked(
        project, registry, platform, capsys):
    connect_recorded(project, url=registry.url, agents=("billing", "order-support"))
    result = run("add", "acme/order-tracking", "--files", "--to-agent", "billing",
                 key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    link = _keyless.read_link(project)
    assert link["files_only"] == {"acme/order-tracking": True}
    assert link["assigned"] == {"billing": {"acme/order-tracking": "latest"}, "order-support": {}}
    _keyless._reset()
    _keyless._check(project, "order-support", link)
    assert "which it was not given" not in capsys.readouterr().err


def test_adding_to_the_agent_later_keeps_the_files_record(project, registry, platform):
    connect_recorded(project, url=registry.url)
    assert run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url).exit_code == 0
    result = run("add", "refund-tone", key="dai_sk_test")
    assert result.exit_code == 0, result.output
    link = _keyless.read_link(project)
    assert link["assigned"]["order-support"] == {"refund-tone": "authored"}
    assert link["files_only"] == {"acme/order-tracking": True}, "rewriting the link keeps it"


def test_files_again_records_a_skill_an_older_decimalai_dropped_from_the_link(
        project, registry, platform):
    connect_recorded(project, url=registry.url)
    assert run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url).exit_code == 0
    connect_recorded(project, url=registry.url)  # rewritten by a decimalai without the table
    again = run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url)
    assert again.exit_code == 0, again.output
    assert _keyless.read_link(project)["files_only"] == {"acme/order-tracking": True}


def test_remove_takes_a_files_skill_out_of_the_link(project, registry, platform):
    registry.add_skill("acme/house-style", description="How Acme writes to customers.")
    connect_recorded(project, url=registry.url)
    for ref in ("acme/order-tracking", "acme/house-style"):
        assert run("add", ref, "--files", key=OWNER_KEY, url=registry.url).exit_code == 0
    result = run("remove", "acme/order-tracking")
    assert result.exit_code == 0, result.output
    assert "keeps it" not in result.output, "no agent was given it"
    assert _keyless.read_link(project)["files_only"] == {"acme/house-style": True}
    assert run("remove", "acme-house-style").exit_code == 0
    link = _keyless.read_link(project)
    assert "files_only" not in link, "the last one out takes the table with it"
    assert (link["agents"], link["assigned"]) == (["order-support"], {"order-support": {}})


def test_files_without_a_key_finds_public_skills_only(project, registry):
    registry.add_skill("acme/house-style", org=OWNER_ORG, public=False)
    connect_recorded(project, url=registry.url)
    result = run("add", "acme/house-style", "--files", url=registry.url)
    assert result.exit_code == 7, result.output
    assert "API key" in result.output
    assert manifest(project) == "" and not (project.skills_root / "acme-house-style").exists()


def test_files_with_to_agent_also_adds_the_skill_to_that_agent(project, registry, platform):
    connect_recorded(project, url=registry.url)
    result = run("add", "acme/order-tracking@1", "--files", "--to-agent", "order-support",
                 key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    assert (project.skills_root / "acme-order-tracking" / "SKILL.md").is_file()
    assert '"acme/order-tracking" = "1"' in manifest(project)
    skill = next(s for s in registry.skills if s.name == "acme/order-tracking")
    assert platform["assigned"] == [(f"/api/v1/agents/order-support/skills/{skill.skill_id}",
                                     {"pin_version_id": skill.versions[0].version_id})]
    assert "added acme/order-tracking to agent 'order-support' on DecimalAI (pinned to v1)" \
        in result.output
    assert _keyless.read_link(project)["assigned"]["order-support"] == {"acme/order-tracking": "1"}
    assert "is unchanged" not in result.output


def test_files_with_to_agent_and_no_key_stops_before_writing_anything(project, registry):
    connect_recorded(project, url=registry.url)
    result = run("add", "acme/order-tracking", "--files", "--to-agent", "order-support",
                 url=registry.url)
    assert result.exit_code == 2
    assert "set DECIMAL_API_KEY" in result.output
    assert manifest(project) == "" and not (project.skills_root / "acme-order-tracking").exists()


def test_files_needs_no_agent_in_a_project_connected_for_several(project, registry, platform):
    connect_recorded(project, url=registry.url, agents=("billing", "order-support"))
    asked = run("add", "acme/order-tracking", key=OWNER_KEY, url=registry.url)
    assert asked.exit_code == 2 and "--files" in asked.output, "the refusal names both ways out"
    result = run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    assert '"acme/order-tracking" = "latest"' in manifest(project)
    assert platform["assigned"] == []
    assert ("agents billing, order-support on DecimalAI are unchanged" in result.output
            and "--to-agent <name>" in result.output)


def test_files_in_a_project_that_is_not_connected_also_adds_to_a_named_agent(
        project, registry, platform):
    result = run("add", "acme/order-tracking", "--files", "--to-agent", "support",
                 key=OWNER_KEY, url=registry.url)
    assert result.exit_code == 0, result.output
    assert '"acme/order-tracking" = "latest"' in manifest(project)
    assert platform["assigned"][0][0].startswith("/api/v1/agents/support/skills/")
    assert not (project.state_dir / "link.toml").exists(), "connecting is agent_config()'s job"
    assert "agent_config(" in result.output, "the project's list is what its agents use"


def test_files_for_a_skill_you_wrote_in_a_connected_project_has_nothing_to_write(
        project, platform):
    connect_recorded(project)
    result = run("add", "refund-tone", "--files", key="dai_sk_test")
    assert result.exit_code == 0, result.output
    assert ("refund-tone is a skill you wrote: its folder, .agents/skills/refund-tone, is "
            "already in the project") in result.output
    assert manifest(project) == "" and platform["synced"] == []


def test_remove_names_only_the_agents_that_were_given_the_skill(project, registry, platform):
    connect_recorded(project, url=registry.url, agents=("billing", "order-support"))
    added = run("add", "acme/order-tracking", "--files", "--to-agent", "billing",
                key=OWNER_KEY, url=registry.url)
    assert added.exit_code == 0, added.output
    result = run("remove", "acme-order-tracking")
    assert result.exit_code == 0, result.output
    assert "removed acme/order-tracking" in result.output
    assert "agent billing keeps it on DecimalAI" in result.output
    assert "order-support" not in result.output, "it was never given the skill"


def test_files_in_a_project_connected_by_0_24_records_no_agent_as_given_it(
        project, registry, platform):
    """A 0.24 link records nothing per agent: what the project listed is read as what was
    copied. A skill --files put in the project afterwards was never copied."""
    connect(project, url=registry.url)
    added = run("add", "acme/order-tracking", "--files", key=OWNER_KEY, url=registry.url)
    assert added.exit_code == 0, added.output
    link = _keyless.read_link(project)
    assert link["files_only"] == {"acme/order-tracking": True}
    assert link["assigned"] == {"order-support": {}}
    result = run("remove", "acme-order-tracking")
    assert result.exit_code == 0, result.output
    assert "keeps it" not in result.output, "agent order-support never had it"
