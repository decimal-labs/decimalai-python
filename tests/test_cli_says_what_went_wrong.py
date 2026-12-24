"""A call to DecimalAI that fails is a sentence in the terminal, whichever command made it.

Hardening run, 2026-12-24: twelve commands (`traces list`, `evaluators list`, `skills list`, …) answered a mistyped key, a
server that was down or an error on our side with a page of Python traceback, and eight others with a link to Mozilla's page
about the status code. A newcomer's first program ended in "Invalid API key" without saying which of its two keys.
"""

import httpx
import pytest
from click.testing import CliRunner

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
