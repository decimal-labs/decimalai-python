"""``decimalai skills sync``: DecimalAI's copy wins a conflict, and your edit is kept.

The CLI sends ``conflict_policy="remote_wins_on_conflict"`` with the checkout's
``install_id``: the platform pushes a body only this checkout changed and pulls anything
DecimalAI changed, marking a pull ``conflict`` when the file holds edits it never stored.
Before such a file is overwritten, it is copied to ``.decimal/backup/``. A platform from
before the rule answers 422 and is asked again with ``newer_wins``; every pull over a
different file then keeps a copy.

Without SKILLS_DIR the sync covers ./skills and the skills you wrote that
``.decimal/skills.toml`` lists (in ``.agents/skills``), never a folder it does not list.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from decimalai import _authored, _keyless
from decimalai.cli.main import cli
from decimalai.skillpkg.project import Project

TONE = ("---\nname: refund-tone\ndescription: How Acme words a refund reply.\n---\n\n"
        "# Refund tone\n\nApologize once, state the refund.\n")
THEIRS = "# Refund tone\n\nEdited on DecimalAI: apologize once, then give the date."


def response(payload, status=200, text=""):
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.json.return_value = payload
    resp.raise_for_status = MagicMock()
    return resp


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in ("DECIMAL_API_KEY", "DECIMALAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / ".agents" / "skills" / "refund-tone"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(TONE, encoding="utf-8")
    project = Project.at(tmp_path)
    _authored.add(project, "refund-tone")
    return project


def sync(client, *args):
    with patch("decimalai.cli.main._make_client", return_value=client):
        return CliRunner().invoke(cli, ["skills", "sync", *args, "--api-key", "k",
                                        "--base-url", "http://localhost:8000"])


def posted(client, call=-1):
    return client._http.post.call_args_list[call].kwargs["json"]


def tone(project) -> Path:
    return project.skills_root / "refund-tone" / "SKILL.md"


def test_the_platform_is_asked_to_let_its_copy_win_a_conflict(project):
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{"name": "refund-tone", "action": "no_change"}]})
    result = sync(client)
    assert result.exit_code == 0, result.output
    body = posted(client)
    assert body["conflict_policy"] == "remote_wins_on_conflict"
    assert body["install_id"], "the platform decides from this checkout's last sync"


def test_without_skills_dir_the_listed_skills_you_wrote_are_synced_and_nothing_else(project):
    other = project.skills_root / "run-tests"
    other.mkdir()
    (other / "SKILL.md").write_text("---\nname: run-tests\ndescription: d\n---\n\n# Run tests\n\nmake test\n")
    client = MagicMock()
    client._http.post.return_value = response({"actions": []})
    result = sync(client)
    assert result.exit_code == 0, result.output
    assert [s["name"] for s in posted(client)["skills"]] == ["refund-tone"]
    assert "Discovered 1 skill(s) under .agents/skills (refund-tone)" in result.output


def test_nothing_listed_and_no_skills_folder_is_nothing_to_sync(project):
    _authored.remove(project, "refund-tone")
    with patch("decimalai.cli.main._make_client") as make:
        result = CliRunner().invoke(cli, ["skills", "sync", "--api-key", "k"])
    make.assert_not_called()
    assert result.exit_code == 0, result.output
    assert "Nothing to sync" in result.output and "decimalai skills add <name>" in result.output


def test_a_conflict_keeps_a_copy_of_your_file_before_decimalais_copy_replaces_it(project):
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{
        "name": "refund-tone", "action": "pulled", "body_markdown": THEIRS,
        "version_number": 3, "conflict": True}]})
    result = sync(client)
    assert result.exit_code == 0, result.output
    assert tone(project).read_text().endswith(THEIRS)
    assert "name: refund-tone" in tone(project).read_text(), "the frontmatter stays"
    (kept,) = list(project.backup_dir.glob("sync-*/refund-tone/SKILL.md"))
    assert kept.read_text() == TONE
    assert "DecimalAI's copy replaced your edits, which are saved at" in result.output
    assert "copy it back and sync again" in result.output
    assert "backup/" in (project.state_dir / ".gitignore").read_text()


def test_a_pull_of_a_file_you_did_not_edit_keeps_no_copy(project):
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{
        "name": "refund-tone", "action": "pulled", "body_markdown": THEIRS,
        "version_number": 3, "conflict": False}]})
    result = sync(client)
    assert result.exit_code == 0, result.output
    assert tone(project).read_text().endswith(THEIRS)
    assert not project.backup_dir.exists()


def test_a_platform_from_before_the_rule_is_asked_again_with_newer_wins(project):
    client = MagicMock()
    client._http.post.side_effect = [
        # The platform's 422 envelope, as api.decimal.ai answered it on 2026-10-22.
        response({}, status=422, text=(
            '{"detail":"Request validation failed","code":"validation_error","details":{"errors":'
            '[{"field":"body.conflict_policy","message":"Input should be \'newer_wins\', '
            '\'local_wins\' or \'remote_wins\'"}]}}')),
        response({"actions": [{"name": "refund-tone", "action": "pulled", "body_markdown": THEIRS,
                               "version_number": 3}]}),
    ]
    result = sync(client)
    assert result.exit_code == 0, result.output
    assert [posted(client, i)["conflict_policy"] for i in (0, 1)] == [
        "remote_wins_on_conflict", "newer_wins"]
    (kept,) = list(project.backup_dir.glob("sync-*/refund-tone/SKILL.md"))
    assert kept.read_text() == TONE, "with no conflict flag, any different file is kept"


def test_another_validation_error_is_shown_not_retried(project):
    client = MagicMock()
    client._http.post.return_value = response(
        {"details": {"errors": [{"field": "skills.0.name", "message": "bad name"}]}},
        status=422, text='{"error":"skills.0.name: bad name"}')
    result = sync(client)
    assert result.exit_code == 1
    assert client._http.post.call_count == 1
    assert "refund-tone: bad name" in result.output and str(tone(project)) in result.output, "the file, not its place in the request"


def test_in_a_connected_project_the_link_records_the_synced_text(project):
    (project.state_dir / "link.toml").write_text(
        'base_url = "https://ws.test"\norg_id = "org-1"\nagents = ["order-support"]\n'
        '[assigned."order-support"]\n"refund-tone" = "authored"\n'
        '[uploaded]\n"refund-tone" = "0000"\n')
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{
        "name": "refund-tone", "action": "pushed", "new_version_number": 2}]})
    result = sync(client)
    assert result.exit_code == 0, result.output
    link = _keyless.read_link(project)
    assert link["uploaded"] == {"refund-tone": _authored.body_hash(project, "refund-tone")}
    assert link["assigned"] == {"order-support": {"refund-tone": "authored"}}, "the rest is kept"


# ── which files a sync takes, and one bad one among them ───────────────────────


def skill(folder: Path, name: str, body: str = "Say the status of the order.") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\nname: {name}\ndescription: Orders.\n---\n\n{body}\n", encoding="utf-8")
    return path


def test_the_copy_kept_before_a_pull_is_never_uploaded(project, tmp_path):
    """`skills sync .` twice after a conflict put the replaced edits back over DecimalAI's copy (hardening run, 2026-12-24)."""
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{
        "name": "refund-tone", "action": "pulled", "body_markdown": THEIRS, "version_number": 3, "conflict": True}]})
    assert sync(client, ".").exit_code == 0
    (kept,) = list(project.backup_dir.glob("sync-*/refund-tone/SKILL.md"))
    client._http.post.return_value = response({"actions": [{"name": "refund-tone", "action": "no_change"}]})
    result = sync(client, ".")
    assert [s["body_markdown"].strip() for s in posted(client)["skills"]] == [THEIRS], result.output
    # Copied back by hand, it is a skill like any other, and a folder named on the command line is taken as it is.
    assert "Discovered 1 skill" in sync(client, str(kept.parent), "--dry-run").output


def test_one_refused_skill_does_not_stop_the_others(project, tmp_path):
    good, bad = skill(tmp_path / "s" / "good", "good"), skill(tmp_path / "s" / "a-bad", "Bad Name")
    client = MagicMock()
    client._http.post.side_effect = [
        response({"details": {"errors": [{"field": "body.skills.0.name", "message": "Value error, use lowercase"}]}}, status=422,
                 text='{"detail": "Request validation failed"}'),
        response({"actions": [{"name": "good", "action": "created", "new_version_number": 1}]}),
    ]
    result = sync(client, "s")
    assert [s["name"] for s in posted(client)["skills"]] == ["good"]
    assert "+ good (v1)" in result.output and "failed      1" in result.output, result.output
    assert str(bad) in result.output and "use lowercase" in result.output and "Value error" not in result.output, result.output
    assert str(good) not in result.output
    assert result.exit_code == 1, "a script must hear that not everything was synced"


def test_two_files_with_one_name_and_two_texts_are_both_left_out(project, tmp_path):
    """Each sync uploaded one over the other, a new version every time."""
    one, two = skill(tmp_path / "s" / "a", "tone", "First text."), skill(tmp_path / "s" / "b", "tone", "Second text.")
    skill(tmp_path / "s" / "c", "same"), skill(tmp_path / "s" / "d", "same"), skill(tmp_path / "s" / "e", "other")
    client = MagicMock()
    client._http.post.return_value = response({"actions": []})
    result = sync(client, "s")
    assert [s["name"] for s in posted(client)["skills"]] == ["same", "other"], result.output
    assert str(one) in result.output and str(two) in result.output and result.exit_code == 1, result.output


def test_a_file_that_is_not_utf8_is_skipped_and_named(project, tmp_path):
    skill(tmp_path / "s" / "good", "good")
    odd = skill(tmp_path / "s" / "odd", "odd")
    odd.write_bytes(b"---\nname: caf\xe9\ndescription: x\n---\n\nbody\n")
    client = MagicMock()
    client._http.post.return_value = response({"actions": [{"name": "good", "action": "no_change"}]})
    result = sync(client, "s")
    assert result.exit_code == 0 and str(odd) in result.output and "UTF-8" in result.output, repr(result.exception)
    assert [s["name"] for s in posted(client)["skills"]] == ["good"]
    scanned = CliRunner().invoke(cli, ["skills", "scan", "s"])
    assert scanned.exit_code == 1 and isinstance(scanned.exception, SystemExit), "an unread file must not pass as clean"
    assert str(odd) in scanned.output and "UTF-8" in scanned.output, scanned.output


# ── what a sync did not do is said, and a file left alone is not an edit ────────


def answers(*actions, **more):
    client = MagicMock()
    client._http.post.return_value = response({"actions": list(actions), **more})
    return client


def pulled(**more):
    return {"name": "refund-tone", "action": "pulled", "body_markdown": THEIRS, "version_number": 3, **more}


def test_what_the_sync_left_alone_is_named(project):
    left = "DecimalAI has a different references/policy.md, which this sync left alone."
    result = sync(answers({"name": "refund-tone", "action": "no_change", "error": left}))
    assert result.exit_code == 0, result.output
    assert f"refund-tone: {left}" in result.output


def test_a_file_or_test_case_that_could_not_be_stored_is_named_and_a_failed_skill_only_once(project):
    result = sync(answers(
        {"name": "refund-tone", "action": "pushed", "new_version_number": 2},
        {"name": "other", "action": "failed", "error": "It was deleted on DecimalAI."},
        failures=[{"name": "refund-tone", "error": "attachments: scripts/big.py is too large"},
                  {"name": "other", "error": "It was deleted on DecimalAI."}]))
    assert "✗ refund-tone: attachments: scripts/big.py is too large" in result.output
    assert result.output.count("It was deleted on DecimalAI.") == 1


def test_an_update_without_a_new_version_does_not_claim_it_was_the_header(project):
    result = sync(answers({"name": "refund-tone", "action": "reconciled_metadata"}))
    assert "~ refund-tone (its details, files or test cases; no new version)" in result.output
    assert "metadata" not in result.output


@pytest.mark.parametrize("edited_since", [False, True])
def test_an_edit_left_alone_by_no_apply_pulls_is_not_pushed_over_decimalais_copy_later(project, edited_since):
    """`--no-apply-pulls` tells DecimalAI's side "taken" all the same, so the next plain sync would
    read the file as the newer of the two and put it over the colleague's text."""
    result = sync(answers(pulled(conflict=True)), "--no-apply-pulls")
    assert tone(project).read_text() == TONE
    assert "refund-tone (v3): changed on DecimalAI and here; your file is as it was" in result.output
    mine = TONE + ("One more line.\n" if edited_since else "")
    tone(project).write_text(mine)

    client = answers(pulled())
    result = sync(client)
    assert posted(client)["conflict_policy"] == "remote_wins"
    assert tone(project).read_text().endswith(THEIRS)
    (kept,) = list(project.backup_dir.glob("sync-*/refund-tone/SKILL.md"))
    assert kept.read_text() == mine
    assert "saved at" in result.output

    # Taken: from here on it is a skill like any other, and the copy put back goes up.
    tone(project).write_text(mine)
    client = answers({"name": "refund-tone", "action": "pushed", "new_version_number": 4})
    sync(client)
    assert [c.kwargs["json"]["conflict_policy"] for c in client._http.post.call_args_list] == ["remote_wins_on_conflict"]


def test_an_old_copy_left_alone_is_replaced_without_a_word_about_edits(project):
    result = sync(answers(pulled(conflict=False)), "--no-apply-pulls")
    assert "refund-tone (v3): changed on DecimalAI; your file is as it was" in result.output
    result = sync(answers(pulled()))
    assert tone(project).read_text().endswith(THEIRS)
    assert not project.backup_dir.exists() and "your edits" not in result.output


def test_a_skill_left_alone_twice_is_still_left_alone_and_the_others_sync_as_usual(project, tmp_path):
    skill(tmp_path / "skills" / "orders", "orders")
    ok = {"name": "orders", "action": "no_change"}
    sync(answers(pulled(conflict=True), ok), "--no-apply-pulls")
    client = MagicMock()
    client._http.post.side_effect = [response({"actions": [ok]}), response({"actions": [pulled()]})]
    result = sync(client, "--no-apply-pulls")
    asked = [([s["name"] for s in c.kwargs["json"]["skills"]], c.kwargs["json"]["conflict_policy"])
             for c in client._http.post.call_args_list]
    assert asked == [(["orders"], "remote_wins_on_conflict"), (["refund-tone"], "remote_wins")]
    assert "✓ no_change   1" in result.output and "✓ pulled      1" in result.output
    client._http.post.side_effect = [response({"actions": [ok]}), response({"actions": [pulled()]})]
    sync(client)
    assert [k.read_text() for k in project.backup_dir.glob("sync-*/refund-tone/SKILL.md")] == [TONE]


def test_a_file_whose_copy_cannot_be_kept_is_not_overwritten(project):
    (project.state_dir / "backup").write_text("in the way")
    result = sync(answers(pulled(conflict=True)))
    assert tone(project).read_text() == TONE
    assert "could not keep a copy" in result.output and "your file is as it was" in result.output
    client = answers(pulled())
    sync(client)
    assert posted(client)["conflict_policy"] == "remote_wins", "and it is still not an edit to push"
