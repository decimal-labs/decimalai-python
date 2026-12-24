"""A call to DecimalAI that fails is a sentence in the terminal, whichever command made it.

Hardening run, 2026-12-24: twelve commands (`traces list`, `evaluators list`, `skills list`, …) answered a mistyped key, a
server that was down or an error on our side with a page of Python traceback, and eight others with a link to Mozilla's page
about the status code. A newcomer's first program ended in "Invalid API key" without saying which of its two keys.
"""

import httpx
import pytest
from click.testing import CliRunner

import decimalai
import decimalai._client as client_module
from decimalai.cli.main import cli

RUN = "00000000-0000-0000-0000-00000000dead"
COMMANDS = [
    ["traces", "list"], ["traces", "show", RUN], ["traces", "stats"], ["evaluators", "list"], ["evaluators", "templates"],
    ["evaluators", "remove", RUN], ["skills", "list"], ["manifests", "list"], ["datasets", "list"], ["datasets", "show", RUN],
    ["datasets", "export", RUN], ["demo", "regression"], ["demo", "skills"], ["demo", "reset"], ["agents", "create", "my-agent"],
]
ANSWERS = {
    "a refused key": (401, "Invalid API key", "DECIMAL_API_KEY"),
    "too many tries with it": (429, "Too many failed authentication attempts.", "Too many failed authentication attempts."),
    "a role that may not": (403, "This key can only read.", "This key can only read."),
    "a fault on our side": (500, "Internal server error", "500"),
}


@pytest.fixture
def server(monkeypatch):
    """Every request of the client is answered by `server["answer"]`."""
    how = {}
    real = httpx.Client

    def fake(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda request: how["answer"](request))
        return real(*args, **kwargs)

    monkeypatch.setattr(client_module.httpx, "Client", fake)
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("DECIMAL_API_KEY", "dai_sk_mistyped")
    return how


def _said(command):
    result = CliRunner().invoke(cli, command)
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output and "mozilla" not in result.output, result.output
    return result.output


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
@pytest.mark.parametrize("what", ANSWERS)
def test_an_answer_that_refuses_is_said_in_the_servers_words(server, command, what):
    status, detail, expected = ANSWERS[what]
    server["answer"] = lambda request: httpx.Response(status, json={"detail": detail}, request=request)
    said = _said(command)
    if command[0] == "agents" and status == 401:  # says it its own way, with the address of this server's settings
        expected = "Invalid API key"
    assert expected in said, said


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_a_server_that_is_not_there_is_said_too(server, command):
    def nobody(request):
        raise httpx.ConnectError("Connection refused", request=request)

    server["answer"] = nobody
    assert "Connection refused" in _said(command)


def test_a_mistake_in_the_program_keeps_its_traceback(server):
    def odd(request):
        raise KeyError("ours")

    server["answer"] = odd
    assert isinstance(CliRunner().invoke(cli, ["traces", "list"]).exception, KeyError)


def test_too_many_benchmarks_at_once_is_not_called_a_plan_limit(server, tmp_path):
    folder = tmp_path / "my-skill"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: my-skill\ndescription: Says when parcels leave.\n---\n\nParcels leave on Mondays.\n")
    server["answer"] = lambda request: httpx.Response(429, json={"detail": "Too many requests. Slow down."}, request=request)
    said = _said(["skills", "benchmark", str(folder)])
    assert "Too many requests. Slow down." in said and "has no attribute" not in said and "plan" not in said


def test_a_program_with_a_refused_key_is_told_which_key(server):
    server["answer"] = lambda request: httpx.Response(401, json={"detail": "Invalid API key"}, request=request)
    with pytest.raises(client_module.DecimalAPIError) as refused:
        client_module.DecimalAIClient(api_key="dai_sk_mistyped").get_agent_prompt("my-agent")
    said = str(refused.value)
    assert "Invalid API key" in said and "DECIMAL_API_KEY" in said and "app.decimal.ai/settings" in said


# ── what is wrong with what was typed ──────────────────────────────────────────


def _usage(command, *expected):
    """A command the program refuses by itself: click's own exit code for that, nothing sent."""
    result = CliRunner().invoke(cli, command)
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 2 and "Traceback" not in result.output, result.output
    for words in expected:
        assert words in result.output, result.output


@pytest.mark.parametrize("score", ["quality", "quality=high", "quality=", "=0.9", " =0.9", "quality=nan", "quality=inf"])
def test_a_score_that_is_not_name_and_number_is_explained(server, score):
    server["answer"] = lambda request: pytest.fail("nothing may be sent")
    _usage(["eval", "push", RUN, "--score", "tone=0.5", "--score", score], score.strip(), "name=value")


def test_a_refused_value_is_named(server):
    server["answer"] = lambda request: httpx.Response(422, json={
        "detail": "Request validation failed", "code": "validation_error", "request_id": "r-1", "details": {"errors": [
            {"field": "query.limit", "message": "Input should be less than or equal to 100"},
            {"field": "body.scores.0.name", "message": "Value error, a score needs a name"}]}}, request=request)
    said = _said(["traces", "list", "--limit", "500"])
    assert "limit: Input should be less than or equal to 100" in said and "scores.0.name: a score needs a name" in said, said
    assert "query.limit" not in said and "Value error" not in said and "r-1" in said, said
    with pytest.raises(client_module.DecimalAPIError) as refused:
        client_module.DecimalAIClient(api_key="dai_sk_x").list_traces(limit=500)
    assert refused.value.server_detail == "Request validation failed" and "less than or equal to 100" in str(refused.value)


@pytest.mark.parametrize("details", [None, [], "x", {"errors": None}, {"errors": "x"}, {"errors": [None, "x", {}]}])
def test_an_answer_without_reasons_reads_as_before(server, details):
    server["answer"] = lambda request: httpx.Response(
        422, json={"detail": "Request validation failed", "details": details}, request=request)
    assert "HTTP 422 Unprocessable" in _said(["traces", "list"])


def test_a_build_that_made_no_rows_is_not_called_built(server):
    server["answer"] = lambda request: httpx.Response(200, json={
        "status": "failed", "version_id": "v-2", "version_number": 2, "row_count": 0, "version_status": "failed"}, request=request)
    said = _said(["datasets", "build", RUN, "--verdict", "repair"])
    assert "Built version" not in said and "no run" in said.lower() and "repair" in said, said


def test_an_export_makes_the_folder_it_is_told_to_write_in(server, tmp_path, monkeypatch):
    monkeypatch.setattr(client_module.DecimalAIClient, "export_dataset", lambda self, *a, **k: '{"q": "Où est ma commande ?"}')
    target = tmp_path / "new" / "folder" / "rows.jsonl"
    result = CliRunner().invoke(cli, ["datasets", "export", RUN, "-o", str(target)])
    assert result.exit_code == 0, repr(result.exception)
    assert target.read_bytes().decode("utf-8") == '{"q": "Où est ma commande ?"}\n'
    said = _said(["datasets", "export", RUN, "-o", str(tmp_path / "new")])
    assert "Could not write" in said, said


def test_two_exported_files_can_be_joined(server, tmp_path, monkeypatch):
    # Without a line break after the last row, `cat a.jsonl b.jsonl` made one broken line of two rows.
    monkeypatch.setattr(client_module.DecimalAIClient, "export_dataset", lambda self, *a, **k: '{"row": 1}\n{"row": 2}')
    target = tmp_path / "rows.jsonl"
    CliRunner().invoke(cli, ["datasets", "export", RUN, "-o", str(target)])
    assert target.read_bytes() == b'{"row": 1}\n{"row": 2}\n'


def test_a_repair_preview_counts_the_runs_it_can_repair(server):
    server["answer"] = lambda request: httpx.Response(200, json={
        "rules": [{"rule_type": "tool_param_rename", "component_name": "ship", "confidence": "high", "details": {}}],
        "previews": [], "total_eligible": 7, "scanned_count": 7, "matching_count": 2}, request=request)
    result = CliRunner().invoke(cli, ["repair", "preview", "--old-manifest-id", "m1", "--new-manifest-id", "m2"])
    assert result.exit_code == 0 and "2 of 7" in result.output, result.output


def test_a_compat_check_prints_the_command_ready_to_run(server):
    server["answer"] = lambda request: httpx.Response(200, json={
        "status": "ok", "keep": 1, "repair": 2, "replay": 0, "drop": 0, "total_traces": 3, "old_version": "v1", "new_version": "v2",
        "old_manifest_id": "m-old", "new_manifest_id": "m-new"}, request=request)
    result = CliRunner().invoke(cli, ["compat-check", "--agent-name", "shop"])
    assert "repair preview --old-manifest-id m-old --new-manifest-id m-new" in result.output, result.output


# ── the key itself ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("typed", ["dai_sk_good\n", " dai_sk_good", "dai_sk_good\r\n", "dai_sk_good "])
def test_a_key_pasted_with_a_line_break_or_a_space_works(server, monkeypatch, typed):
    sent = []

    def answer(request):
        sent.append(request.headers["authorization"])
        return httpx.Response(200, json={"traces": [], "total": 0}, request=request)

    server["answer"] = answer
    monkeypatch.setenv("DECIMAL_API_KEY", typed)
    assert CliRunner().invoke(cli, ["traces", "list"]).exit_code == 0
    assert CliRunner().invoke(cli, ["traces", "list", "--api-key", typed]).exit_code == 0
    client_module.DecimalAIClient(api_key=typed).list_traces()
    assert sent == ["Bearer dai_sk_good"] * 3


@pytest.mark.parametrize("typed", ["“dai_sk_good”", "dai_sk_go\nod", "dai_sk_go\u200bod"])
def test_a_key_with_a_character_no_key_has_is_refused_without_repeating_it(server, monkeypatch, typed):
    server["answer"] = lambda request: pytest.fail("nothing may be sent")
    monkeypatch.setenv("DECIMAL_API_KEY", typed)
    for command in (["traces", "list"], ["init", "--no-test-trace"], ["skills", "status"]):
        result = CliRunner().invoke(cli, command)
        assert isinstance(result.exception, SystemExit) and result.exit_code == 2, repr(result.exception)
        assert "API key" in result.output and "dai_sk_go" not in result.output, result.output
    with pytest.raises(decimalai._config.DecimalConfigError) as refused:
        decimalai.init(api_key=typed, verify=False)
    assert "API key" in str(refused.value) and "dai_sk_go" not in str(refused.value)


# ── the first check ────────────────────────────────────────────────────────────


@pytest.fixture
def platform():
    """A real address, because `init` sends its run from a background thread. `platform.refuse` is the answer to a run."""
    import http.server
    import json
    import threading
    from types import SimpleNamespace

    here = SimpleNamespace(refuse=None, posts=[])

    class Answers(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _say(self, status, body):
            content = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            self._say(200, {"scope": "global", "workspace_id": None})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            here.posts.append(self.path)
            if here.refuse:
                return self._say(*here.refuse)
            self._say(200, {"manifest_id": "m-1", "trace_id": "t-1", "id": "t-1", "status": "ok"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    here.url = f"http://127.0.0.1:{server.server_port}"
    yield here
    server.shutdown()


def _init(platform, tmp_path):
    import os
    import subprocess
    import sys

    env = {**os.environ, "DECIMAL_API_KEY": "dai_sk_good", "DECIMAL_BASE_URL": platform.url, "PYTHONPATH": os.getcwd()}
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "decimalai.cli", "init"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


def test_init_says_the_test_run_arrived_only_when_it_did(platform, tmp_path):
    good = _init(platform, tmp_path)
    assert good.returncode == 0 and "Test trace sent successfully" in good.stdout, good.stdout + good.stderr
    assert any("traces" in path for path in platform.posts)
    platform.refuse = (403, {"detail": "This key can only read"})
    bad = _init(platform, tmp_path)
    assert "sent successfully" not in bad.stdout and "This key can only read" in bad.stdout, bad.stdout + bad.stderr
