"""A refused manifest registration must not cost the trace.

Measured on production: 1,315 `POST /api/v1/traces` answered 400 in the 48 h to
2026-09-04T09:33Z, every one from `decimalai-sdk/0.13.1`, every one
"Trace validation failed: manifest_id '...' does not exist". `b974726` (in
0.13.1) stopped a refusal being CACHED for the life of the process, but the
trace in hand when the refusal happened still shipped the snapshot's LOCAL id,
and `require_manifest_on_ingest` rejects that -- so every refused registration
still cost exactly one trace.

The window it has to bridge is a Cloud Run revision with no available instance:
it answers 429 in ~0 ms, with no Retry-After, for tens of seconds. The
registration ladder in `langchain._register_snapshot` runs on the CALLER's
thread at root-run end, so it is deliberately 0.6 s of its own sleeping and
cannot bridge one.

Hermetic. The stub below is the production contract in miniature: `POST
/api/v1/manifests` aborts at admission for the first 30 (virtual) seconds and
then works, and `POST /api/v1/traces` 400s on any manifest_id it never stored.
`time.sleep` is replaced by a virtual clock, so the 30 s window costs no real
time and the assertion is on the SERVER's counters, not on timing.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest

import decimalai
import decimalai._config as cfg
import decimalai.langchain as lc
from decimalai._client import DecimalAIClient, DecimalRateLimitError, _MAX_RETRIES
from decimalai.schema.manifest import ManifestTracker

# The stub's clock. Every `time.sleep` in the process advances it instead of
# waiting, so a 30 s outage runs in milliseconds and stays deterministic.
_CLOCK = [0.0]
# A list, not a bare float: the handler reads it at request time and two of
# the tests move the window without restarting the server.
_WINDOW = [30.0]


class _Prod(BaseHTTPRequestHandler):
    """Cloud Run + `require_manifest_on_ingest`, in miniature."""

    stored: set = set()
    rejected: list = []
    accepted: list = []
    aborted: list = []

    def log_message(self, *a):  # noqa: A003 - silence the stdlib access log
        pass

    def _reply(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"null")

        if self.path.startswith("/api/v1/manifests"):
            if _CLOCK[0] < _WINDOW[0]:
                # Verbatim shape of the production abort: 429, no Retry-After.
                type(self).aborted.append(_CLOCK[0])
                return self._reply(429, {
                    "detail": "The request was aborted because there was no "
                              "available instance."})
            type(self).stored.add("mf-real")
            return self._reply(200, {"manifest_id": "mf-real", "status": "created"})

        if self.path.startswith("/api/v1/traces"):
            mid = (payload or {}).get("manifest_id")
            if mid not in type(self).stored:
                type(self).rejected.append(mid)
                return self._reply(400, {
                    "detail": "Trace validation failed: manifest_id "
                              f"'{mid}' does not exist"})
            type(self).accepted.append(payload.get("id"))
            return self._reply(200, {"status": "ok", "trace_id": payload.get("id")})

        return self._reply(404, {"detail": "not found"})

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/api/v1/manifests"):
            return self._reply(200, {"manifests": []})
        return self._reply(404, {"detail": "not found"})


@pytest.fixture
def prod(monkeypatch):
    _CLOCK[0] = 0.0
    _WINDOW[0] = 30.0
    _Prod.stored = set()
    _Prod.rejected = []
    _Prod.accepted = []
    _Prod.aborted = []

    def _virtual_sleep(seconds):
        _CLOCK[0] += float(seconds or 0.0)

    monkeypatch.setattr("time.sleep", _virtual_sleep)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Prod)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    decimalai.init(api_key="dai_sk_test", base_url=base, verify=False)

    monkeypatch.setattr(lc, "_manifest_id", None)
    monkeypatch.setattr(lc, "_manifest_tracker", ManifestTracker())
    monkeypatch.setattr(lc, "_manifest_ids", {})
    monkeypatch.setattr(lc, "_manifest_hashes", {})
    monkeypatch.setattr(lc, "_unregistered_agents", set())
    monkeypatch.setattr(lc, "_manifest_adoption_probed", set())
    monkeypatch.setattr(lc, "_explicit_manifest_config", None)
    for name in ("_pending_snapshots", "_last_registration_error"):
        if hasattr(lc, name):
            monkeypatch.setattr(lc, name, {})

    yield _Prod

    srv.server_close()
    cfg._config = None
    cfg._client = None


def _one_run(agent="support-bot"):
    """One root run with a model to declare -- the shape that registers."""
    state = lc._RunState(uuid4())
    state.agent_hint = agent
    state.seen_model = {"provider": "google", "model": "gemini-3.6-flash"}
    return state


def test_a_restart_window_costs_no_trace_and_produces_no_400(prod):
    """THE bug. The whole run happens inside a 30 s admission-abort window.

    RED before the fix: `_register_snapshot`'s 0.6 s ladder is exhausted well
    inside the window, `_auto_send` posts the trace under the snapshot's local
    id, and the stub answers 400 exactly as production does -- `rejected` is
    non-empty and `accepted` is empty.
    """
    handler = lc.CallbackHandler(auto_send=False, agent_name="support-bot")
    handler._auto_send(_one_run())
    cfg._sender.flush(timeout=60.0)

    assert prod.aborted, "the stub never actually refused a registration"
    assert prod.rejected == [], (
        "the SDK posted a trace under a manifest_id the platform never stored; "
        f"the platform answered 400 for {prod.rejected}"
    )
    assert len(prod.accepted) == 1, "the trace was lost instead of held"
    assert lc._manifest_ids["support-bot"] == "mf-real"
    assert "support-bot" not in lc._unregistered_agents


def test_a_registration_that_never_recovers_still_never_posts_a_bad_id(prod):
    """The other end of the ladder: an outage longer than the SDK will wait.

    The trace is lost either way -- but it must not be spent on a request whose
    400 is a certainty, and the failure must land on the sender so
    `export_status()` names it.
    """
    _WINDOW[0] = 1e9
    handler = lc.CallbackHandler(auto_send=False, agent_name="support-bot")
    handler._auto_send(_one_run())
    cfg._sender.flush(timeout=60.0)
    assert prod.rejected == [], "a doomed id was posted anyway"
    assert prod.accepted == []
    status = decimalai.export_status()
    assert status.last_manifest_error, "the registration failure is not observable"


def test_a_healthy_platform_is_untouched(prod):
    """Guard against over-correcting: with no outage the send path is the old one."""
    _WINDOW[0] = 0.0
    handler = lc.CallbackHandler(auto_send=False, agent_name="support-bot")
    handler._auto_send(_one_run())
    cfg._sender.flush(timeout=30.0)
    assert prod.aborted == []
    assert prod.rejected == []
    assert len(prod.accepted) == 1


# ── the generic tracer takes the same route ────────────────────────
#
# `@decimalai.trace` / `start_trace` is the adapter the DecimalAI fleet runs on
# EVERY session (fleet/workloads/session.py:3927), langchain or not, so it is
# the larger half of the production 400s. Its failure branch stamps the
# snapshot's synthetic id and rolls the tracker back -- the next trace
# re-registers, but the trace in hand is still spent on a certain 400.


@pytest.fixture
def generic_state(monkeypatch):
    import decimalai.generic as g

    monkeypatch.setattr(g, "_manifest_tracker", ManifestTracker())
    return g


def test_the_generic_tracer_also_holds_the_trace(prod, generic_state):
    with decimalai.start_trace(agent_name="native-bot") as t:
        t.log_llm_call(
            model="gemini-3.6-flash",
            input=[{"role": "user", "content": "hi"}],
            output={"role": "assistant", "content": "hello"},
        )
    cfg._sender.flush(timeout=60.0)

    assert prod.aborted, "the stub never actually refused a registration"
    assert prod.rejected == [], (
        "the generic tracer posted a trace under a synthetic manifest_id; "
        f"the platform answered 400 for {prod.rejected}"
    )
    assert len(prod.accepted) == 1, "the trace was lost instead of held"
    with decimalai.start_trace(agent_name="native-bot", auto_send=False) as later:
        pass
    assert later.build_trace().manifest_id == "mf-real"


# ── every run of an outage is held, not only the first ───────────────────────


def _outage(prod, monkeypatch, one_run):
    """Four runs end while the platform refuses every version. Then it is back, and the sender gets to them."""
    waiting = []
    monkeypatch.setattr(cfg._sender, "submit", lambda job, *args: waiting.append((job, args)))
    _WINDOW[0] = 1e9
    for _ in range(4):
        one_run()
    assert len(waiting) == 4 and not prod.accepted, "the stub never actually refused a registration"
    _WINDOW[0] = 0.0
    for job, args in waiting:
        job(*args)


def test_every_langchain_run_of_an_outage_arrives(prod, monkeypatch):
    """The first held trace got the version stored; the others then found nothing left to register, took that
    for a refusal and were given up."""
    handler = lc.CallbackHandler(auto_send=False, agent_name="support-bot")
    _outage(prod, monkeypatch, lambda: handler._auto_send(_one_run()))
    assert len(prod.accepted) == 4
    assert prod.rejected == []


def test_every_generic_run_of_an_outage_arrives(prod, generic_state, monkeypatch):
    def one_run():
        with decimalai.start_trace(agent_name="native-bot") as t:
            t.log_llm_call(model="gemini-3.6-flash", input=[], output={"content": "hello"})

    _outage(prod, monkeypatch, one_run)
    assert len(prod.accepted) == 4
    assert prod.rejected == []


# ── The other four adapters, extended 2026-09-05 ────────────────────────────────
#
# langchain and generic were fixed first because they are what the fleet runs. ADK,
# LlamaIndex, OpenAI Agents and the Claude Agent SDK had the SAME defect with NO
# retry ladder at all — a single attempt — so a customer on any of them lost a trace
# one-for-one on any admission abort. ADK especially: this release is the one that
# started writing ADK agents for people to run.
#
# Two shapes of loss, one cause. adk and llamaindex stamped the local snapshot id and
# the platform answered `400 manifest_id ... does not exist`; openai_agents and
# claude_agent_sdk shipped no manifest_id at all and a strict backend answered
# `400 manifest_id is required`. Both lose the trace.

import importlib

import pytest


@pytest.mark.parametrize("module_name", [
    "decimalai.adk",
    "decimalai.llamaindex",
    "decimalai.openai_agents",
    "decimalai.claude_agent_sdk",
])
def test_every_adapter_can_rereg_ister_on_the_sender_thread(module_name):
    """Each adapter carries the hold: somewhere to remember a refused registration,
    and a retry that runs off the caller's thread.

    A static check on purpose. Driving four adapters' real registration paths needs
    four framework fixtures; what must never silently disappear is the pair itself,
    and its absence is exactly what the 1,315 lost traces were made of.
    """
    mod = importlib.import_module(module_name)
    src = open(mod.__file__).read()

    assert "_pending_manifests" in src, (
        f"{module_name} has nowhere to remember a refused registration, so a trace "
        f"ships under an id the platform never stored"
    )
    assert "_reregister_refused" in src, (
        f"{module_name} cannot re-attempt a refused registration off the caller's thread"
    )
    assert "submit_trace_pending_manifest" in src, (
        f"{module_name} does not hold the trace — it hands it to the plain sender, which "
        f"posts it immediately under whatever id it has"
    )
    # The retry must not spin on a credential refusal: 401/403 will not become a
    # different answer by waiting, and five jittered attempts of it is just latency.
    assert '"401"' in src and '"403"' in src, (
        f"{module_name} retries a credential refusal, which cannot succeed"
    )


# ── A refusal must not be multiplied ─────────────────────────────────────────
#
# 2026-10-19: a restart of the DecimalAI fleet sent 574 `POST /api/v1/manifests`
# in ~30 minutes, most of them retries, while the backend's one instance stayed
# saturated. Every retry loop on this path wrapped another one. A held trace sent
# 4 registrations from the client's ladder on the caller's thread, then 5 sender
# steps x 4 = 20 more: 24. The generic tracer re-ran the client's ladder three
# times on the caller's thread (32), and LangChain's re-registration also ran its
# own loop inside every sender step (72). Now: the client's ladder once on the
# caller's thread, then ONE request per sender step.

_REGISTRATIONS_PER_HELD_TRACE = (_MAX_RETRIES + 1) + len(cfg._MANIFEST_RETRY_BACKOFFS_S)


def test_one_held_langchain_trace_costs_a_bounded_number_of_registrations(prod):
    _WINDOW[0] = 1e9
    handler = lc.CallbackHandler(auto_send=False, agent_name="support-bot")
    handler._auto_send(_one_run())
    cfg._sender.flush(timeout=60.0)
    assert len(prod.aborted) == _REGISTRATIONS_PER_HELD_TRACE, (
        f"one refused trace sent {len(prod.aborted)} registrations to a platform that "
        f"was refusing them; the bound is {_REGISTRATIONS_PER_HELD_TRACE}"
    )
    assert prod.rejected == []


def test_one_held_generic_trace_costs_a_bounded_number_of_registrations(prod, generic_state):
    _WINDOW[0] = 1e9
    with decimalai.start_trace(agent_name="native-bot") as t:
        t.log_llm_call(
            model="gemini-3.6-flash",
            input=[{"role": "user", "content": "hi"}],
            output={"role": "assistant", "content": "hello"},
        )
    cfg._sender.flush(timeout=60.0)
    assert len(prod.aborted) == _REGISTRATIONS_PER_HELD_TRACE, (
        f"one refused trace sent {len(prod.aborted)} registrations to a platform that "
        f"was refusing them; the bound is {_REGISTRATIONS_PER_HELD_TRACE}"
    )
    assert prod.rejected == []


def _held_trace():
    return SimpleNamespace(agent_name="support-bot", id="t-1", manifest_id=None)


def test_the_sender_waits_before_every_attempt_and_spans_a_restart(monkeypatch):
    """The step that used to go out the instant the caller's ladder was refused now
    waits too, and the ladder spans half the sum of its ceilings whatever the draws."""
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    attempted_after = []

    def reregister():
        attempted_after.append(len(waits))
        return None

    with pytest.raises(RuntimeError, match="still refused"):
        cfg._ingest_when_manifest_lands(None, _held_trace(), reregister)

    assert attempted_after == [1, 2, 3, 4, 5], "an attempt went out without a wait first"
    for wait, ceiling in zip(waits, cfg._MANIFEST_RETRY_BACKOFFS_S):
        assert ceiling / 2 <= wait <= ceiling
    assert sum(waits) >= sum(cfg._MANIFEST_RETRY_BACKOFFS_S) / 2


def test_the_sender_waits_are_random(monkeypatch):
    """Processes that lost their instance together must not re-attempt together."""
    first_waits = set()
    for _ in range(20):
        waits = []
        monkeypatch.setattr("time.sleep", waits.append)
        with pytest.raises(RuntimeError):
            cfg._ingest_when_manifest_lands(None, _held_trace(), lambda: None)
        first_waits.add(waits[0])
    assert len(first_waits) == 20


def test_each_sender_step_is_one_request_and_honours_retry_after(monkeypatch):
    """Through a real client: the client's own ladder does not run inside a step,
    and the platform's Retry-After lands under the sender's next wait."""
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    client = DecimalAIClient(api_key="dai_sk_test", base_url="http://localhost:9999")
    shed = httpx.Response(
        429,
        headers={"Retry-After": "10"},
        json={"detail": "Server is shedding background load. Retry shortly."},
        request=httpx.Request("POST", "http://localhost:9999/api/v1/manifests"),
    )

    def reregister():
        try:
            client._request_with_retry("POST", "/api/v1/manifests", json={})
        except DecimalRateLimitError:
            return None

    with patch.object(client._http, "request", return_value=shed) as mock_req:
        with pytest.raises(RuntimeError):
            cfg._ingest_when_manifest_lands(client, _held_trace(), reregister)

    assert mock_req.call_count == len(cfg._MANIFEST_RETRY_BACKOFFS_S)
    assert len(waits) == len(cfg._MANIFEST_RETRY_BACKOFFS_S), "the client slept inside a step"
    assert waits[0] <= cfg._MANIFEST_RETRY_BACKOFFS_S[0], "no Retry-After had been seen yet"
    for wait, ceiling in zip(waits[1:], cfg._MANIFEST_RETRY_BACKOFFS_S[1:]):
        assert 10.0 + ceiling / 2 <= wait <= 10.0 + ceiling
