"""A DecimalAI that takes connections and never answers doesn't hold an agent back.

On 0.32 the prompt was read three times at 15 s each before the fallback was used, and every
run then waited 30 s for its version to be stored (90 s in LangChain and with
``@decimalai.trace``, which asked three times), though the background sender stores it anyway.
An agent that can go on without the answer now waits `_PROGRAM_WAIT_S` for it, once.

The servers here are real sockets, because the limits under test are httpx's.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import decimalai
from decimalai import _client, _config, _keyless, skill_router
from decimalai._agent import _open_prompt, read_prompt
from decimalai._client import DecimalAIClient, _answer_within, _one_attempt_per_request
from decimalai.schema.manifest import extract_from_config

LIMIT = 0.6
SAVED = {"agent_name": "reader", "agent_id": "a1", "system_prompt": "Saved.", "version_number": 1,
         "version_mode": "latest"}


class _Server:
    """Answers after ``delay`` seconds (never, for None) and keeps what it was asked."""

    def __init__(self):
        self.delay, self.asked, self.no_agent = 0.0, [], False
        self._stop = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _go(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.asked.append((self.command, self.path.split("?")[0]))
                if outer._stop.wait(60 if outer.delay is None else outer.delay):
                    return
                status, answer = outer.answer(self.command, self.path, body)
                data = json.dumps(answer).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up

            do_GET = do_POST = _go

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def answer(self, method, path, body):
        if path.endswith("/manifests"):
            return 200, {"manifest_id": "m-1", "is_new": True}
        if self.no_agent and "/prompt" in path:
            return 404, {"detail": "Agent 'reader' not found", "code": "agent_not_found"}
        return 200, SAVED

    def count(self, what):
        return sum(what in path for _, path in self.asked)

    def close(self):
        self._stop.set()
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.close()


@pytest.fixture
def client(server, monkeypatch):
    monkeypatch.setattr(_client, "_PROGRAM_WAIT_S", LIMIT)
    monkeypatch.setattr(_client, "_LEAST_TRY_S", 0.1)
    monkeypatch.setattr(_keyless, "_FIRST_RUN_WAIT_S", LIMIT)
    c = DecimalAIClient(api_key="dai_sk_test", base_url=server.url)
    monkeypatch.setattr(_config, "_client", c)
    monkeypatch.setattr(_config, "_config", _config.DecimalConfig(
        api_key="dai_sk_test", base_url=server.url, enabled=True))
    yield c
    c.close()


def _took(call):
    started = time.monotonic()
    try:
        result = call()
    except Exception as exc:
        result = exc
    return result, time.monotonic() - started


def _version():
    return extract_from_config(agent_name="reader", prompts={"system": "Be brief."})


def test_the_limits_a_program_waits_for():
    assert 3.0 <= _client._PROGRAM_WAIT_S <= 5.0
    assert _client._PROGRAM_CONNECT_S < _client._PROGRAM_WAIT_S
    assert _keyless._FIRST_RUN_WAIT_S <= 10.0


# ── the prompt ───────────────────────────────────────────────────────────────


def test_the_fallback_is_used_after_one_short_try(server, client):
    server.delay = None
    prompt, took = _took(lambda: read_prompt("reader", fallback="The code's."))
    assert (prompt.system_prompt, prompt.is_fallback) == ("The code's.", True)
    assert took < 2 * LIMIT
    assert len(server.asked) == 1


def test_the_saved_copy_comes_before_the_fallback(server, client):
    read_prompt("reader", fallback="The code's.")
    server.delay = None
    prompt, took = _took(lambda: read_prompt("reader", fallback="The code's."))
    assert (prompt.system_prompt, prompt.is_fallback) == ("Saved.", True)
    assert took < 2 * LIMIT


@pytest.mark.parametrize("status", [429, 500, 503, 520, 521, 525, 530])
def test_an_answer_that_says_it_is_down_is_an_outage(server, client, monkeypatch, status):
    """521 is Cloudflare's "the server is down". It stopped an agent that had a fallback."""
    monkeypatch.setattr(server, "answer", lambda *a: (status, {"detail": "down"}))
    assert read_prompt("reader", fallback="The code's.").system_prompt == "The code's."


@pytest.mark.parametrize("status", [401, 403, 422])
def test_an_answer_that_says_no_is_not(server, client, monkeypatch, status):
    monkeypatch.setattr(server, "answer", lambda *a: (status, {"detail": "no"}))
    with pytest.raises(Exception):
        read_prompt("reader", fallback="The code's.")


def test_a_slow_answer_is_used(server, client):
    server.delay = LIMIT / 2
    assert read_prompt("reader", fallback="The code's.").system_prompt == "Saved."


def test_with_nothing_to_run_on_the_read_is_as_patient_as_before(server, client):
    """Here the program would stop, so it keeps the usual tries."""
    server.delay = 1.5 * LIMIT
    assert read_prompt("reader").system_prompt == "Saved."


def test_skills_are_not_waited_for_right_after_a_prompt_that_never_came(server, client):
    server.delay = None
    read_prompt("reader", fallback="The code's.")
    router = skill_router.SkillRouter(api_key="dai_sk_test", base_url=server.url)
    result, took = _took(lambda: router.smart_route("hello", agent_name="reader"))
    assert not result["skills"]
    assert took < 0.3
    assert server.count("/skills/") == 0


def test_an_agent_that_cannot_be_created_runs_on_the_fallback(server, client, monkeypatch, caplog):
    server.no_agent = True
    answer = server.answer

    def then_silent(method, path, body):
        server.delay = None
        return answer(method, path, body)

    monkeypatch.setattr(server, "answer", then_silent)
    prompt, took = _took(lambda: _open_prompt("reader", "The code's."))
    assert (prompt.system_prompt, prompt.is_fallback) == ("The code's.", True)
    assert took < 3 * LIMIT
    assert "could not create agent 'reader'" in caplog.text


# ── the agent's version ──────────────────────────────────────────────────────


def test_only_the_first_run_waits_for_its_version_to_be_stored(server, client):
    server.delay = None
    error, took = _took(lambda: client.register_manifest(_version()))
    assert isinstance(error, httpx.TimeoutException) and took < 2 * LIMIT
    for _ in range(3):
        error, took = _took(lambda: client.register_manifest(_version()))
        assert isinstance(error, httpx.TimeoutException) and took < 0.1
    assert server.count("/manifests") == 1


def test_the_background_sender_still_stores_it(server, client):
    server.delay = None
    _took(lambda: client.register_manifest(_version()))
    server.delay = 1.5 * LIMIT  # longer than a run waits
    with _one_attempt_per_request():
        assert client.register_manifest(_version())["manifest_id"] == "m-1"


def test_runs_wait_for_their_version_again_once_it_can_be_stored(server, client, monkeypatch):
    monkeypatch.setattr(_client, "_REGISTER_LATER_S", 0.0)
    server.delay = None
    _took(lambda: client.register_manifest(_version()))
    server.delay = 0.0
    assert client.register_manifest(_version())["manifest_id"] == "m-1"


def test_a_version_registered_by_hand_is_waited_for(server, client):
    """`decimalai.register_manifest()` returns the platform's answer, so it takes the time it needs."""
    server.delay = 1.5 * LIMIT
    decimalai.register_manifest(agent_name="reader", prompts={"system": "Be brief."})
    assert server.count("/manifests") == 1


def test_a_traced_function_asks_once(server, client, monkeypatch):
    """`@decimalai.trace` asked three times, each for the client's whole timeout."""
    monkeypatch.setattr(_config._sender, "submit", lambda *args, **kwargs: None)  # it isn't waited for
    server.delay = None

    @decimalai.trace(agent_name="reader")
    def run():
        return "done"

    result, took = _took(run)
    assert result == "done"
    assert took < 3 * LIMIT
    assert server.count("/manifests") == 1


# ── the pieces ───────────────────────────────────────────────────────────────


def test_the_limit_is_for_all_tries_together(server, client, monkeypatch):
    monkeypatch.setattr(server, "answer", lambda *a: (503, {"detail": "no"}))
    with _answer_within(LIMIT):
        error, took = _took(lambda: client._request_with_retry("GET", "/x"))
    assert isinstance(error, Exception) and took < 2 * LIMIT


def test_copying_the_skills_to_the_agent_stops_at_the_first_silence(server, client):
    """Each of the project's skills is one request; none after the first is worth waiting for."""
    server.delay = None
    router = skill_router.SkillRouter(api_key="dai_sk_test", base_url=server.url)
    todo = {name: _keyless._Wanted(f"id-{name}", None, "latest", name) for name in ("a", "b", "c")}
    error, took = _took(lambda: _keyless._assign(router, "reader", todo))
    assert _keyless._unanswered(error)
    assert took < 2 * LIMIT
    assert len(server.asked) == 1


def test_one_more_failure_pauses_a_host_again():
    breaker = skill_router._CircuitBreaker(threshold=3, cooldown_s=0.05)
    breaker.open_now(httpx.ReadTimeout("no answer"))
    assert breaker.is_open()
    time.sleep(0.06)
    assert not breaker.is_open(), "a call may ask"
    breaker.record_failure(httpx.ReadTimeout("no answer"))
    assert breaker.is_open(), "and its failure pauses the host again"
