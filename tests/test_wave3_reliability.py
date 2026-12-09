"""Regression tests for Wave 3 SDK reliability & env-var consistency."""

from __future__ import annotations

import logging
import signal
import threading
import time
from concurrent.futures import Future
from unittest.mock import MagicMock

import pytest

import decimalai
from decimalai import _config as cfg
from decimalai.decorators import _python_type_to_json_schema


def test_pep604_optional_schema():
    assert _python_type_to_json_schema(str | None) == {"type": "string", "nullable": True}
    assert _python_type_to_json_schema(list[int] | None) == {
        "type": "array",
        "items": {"type": "integer"},
        "nullable": True,
    }


def test_init_accepts_decimalai_base_url_alias(monkeypatch):
    monkeypatch.delenv("DECIMAL_BASE_URL", raising=False)
    monkeypatch.setenv("DECIMALAI_BASE_URL", "https://custom.example.com/")
    decimalai.init(api_key="dai_sk_test_alias", verify=False)
    assert cfg._config is not None
    assert cfg._config.base_url == "https://custom.example.com"


def test_init_does_not_corrupt_state_when_verify_fails(monkeypatch):
    monkeypatch.delenv("DECIMALAI_SKIP_VERIFY", raising=False)
    decimalai.init(api_key="dai_sk_good", base_url="https://good.example.com", verify=False)
    good_config = cfg._config
    good_client = cfg._client

    from decimalai import _client as client_mod

    closed_new: list[bool] = []
    orig_cls = client_mod.DecimalAIClient

    class TrackingClient(orig_cls):
        def close(self) -> None:
            closed_new.append(True)
            super().close()

    monkeypatch.setattr(client_mod, "DecimalAIClient", TrackingClient)
    monkeypatch.setattr(
        decimalai,
        "_verify_backend_at_init",
        MagicMock(side_effect=RuntimeError("bad key")),
    )

    with pytest.raises(RuntimeError, match="bad key"):
        decimalai.init(api_key="dai_sk_bad", base_url="https://bad.example.com", verify=True)

    assert cfg._config is good_config
    assert cfg._client is good_client
    assert closed_new == [True]


def test_background_sender_requeues_timed_out_future():
    sender = cfg.BackgroundSender()
    f: Future = Future()
    with sender._pending_lock:
        sender._pending.append(f)

    sender.flush(timeout=0.01, give_up_on_stall=False)
    with sender._pending_lock:
        assert f in sender._pending

    f.set_result("done")
    sender.flush(timeout=0.5, give_up_on_stall=False)
    with sender._pending_lock:
        assert sender._pending == []


def test_manifest_retry_caps_retry_after(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    from decimalai import _client

    class FakeLadder:
        retry_after = 99999.0

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(_client, "_one_attempt_per_request", lambda: FakeLadder())
    calls = 0

    def reregister():
        nonlocal calls
        calls += 1
        return "m_ok" if calls == 2 else None

    client = MagicMock()
    trace = MagicMock()
    cfg._ingest_when_manifest_lands(client, trace, reregister)
    assert len(sleeps) == 2
    assert sleeps[1] <= cfg._MAX_MANIFEST_RETRY_AFTER_S + 4.0


def test_unknown_decimal_auto_trace_warns_and_does_not_claim_success(monkeypatch, caplog):
    monkeypatch.setenv("DECIMAL_API_KEY", "dai_sk_test")
    monkeypatch.setenv("DECIMAL_AUTO_TRACE", "openai_agents")
    init_spy = MagicMock()
    monkeypatch.setattr(decimalai, "init", init_spy)

    with caplog.at_level(logging.INFO, logger="decimalai"):
        decimalai._auto_init_from_env()

    init_spy.assert_not_called()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("unrecognized DECIMAL_AUTO_TRACE" in m and "openai-agents" in m for m in warnings)
    assert not any("auto-initialized" in r.getMessage() for r in caplog.records)


def test_sigterm_handler_does_not_deadlock_if_lock_held(monkeypatch):
    lock = threading.Lock()
    lock.acquire()
    installed = {}
    prev_called = []

    monkeypatch.setattr(decimalai, "_sigterm_registered", False)
    monkeypatch.setattr(decimalai, "_SIGTERM_DRAIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(signal, "getsignal", lambda _s: lambda *_a: prev_called.append(True))
    monkeypatch.setattr(signal, "signal", lambda _s, h: installed.setdefault("h", h))
    monkeypatch.setattr(decimalai, "_flush_otel_pipelines", lambda: lock.acquire())

    try:
        decimalai._register_sigterm_flush()
        start = time.monotonic()
        installed["h"](signal.SIGTERM, None)
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
        assert prev_called == [True]
    finally:
        lock.release()


def test_client_quotes_agent_name_in_compat_and_impact():
    from decimalai._client import DecimalAIClient

    client = DecimalAIClient(api_key="dai_sk_test", base_url="https://api.decimal.ai")
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"status": "ok"}
    client._http = MagicMock()
    client._http.request.return_value = mock_resp

    client.compat_check("my agent/v2")
    assert client._http.request.call_args_list[0].args == (
        "GET",
        "/api/v1/agents/my%20agent%2Fv2/compat-summary",
    )

    client.impact_report("my agent/v2")
    assert client._http.request.call_args_list[1].args == (
        "GET",
        "/api/v1/agents/my%20agent%2Fv2/impact-report",
    )


def test_client_quotes_dynamic_ids_and_retries_reads(monkeypatch):
    import decimalai._client as client_mod

    monkeypatch.setattr(client_mod, "_backoff_delay", lambda _attempt, _ra=None: 0.0)
    client = client_mod.DecimalAIClient(api_key="dai_sk_test", base_url="https://api.decimal.ai")
    ok = MagicMock(status_code=200, headers={}, text="")
    ok.json.return_value = {"ok": True}
    transient = MagicMock(status_code=503, headers={})
    client._http = MagicMock()
    client._http.request.side_effect = [transient, ok]

    assert client.get_trace("a/b%20c") == {"ok": True}
    assert client._http.request.call_count == 2
    assert client._http.request.call_args_list[0].args == ("GET", "/api/v1/traces/a%2Fb%2520c")

    client._http.request.reset_mock(side_effect=True)
    client._http.request.return_value = ok
    client.get_manifest("m/1")
    client.diff_manifest("m/1")
    client.get_regression_check("rc/1")
    client.remove_evaluator("ev/1")
    client.get_dataset("ds/1")
    monkeypatch.setattr(client, "resolve_version_id", lambda _d, _v: "v/1")
    client.export_dataset("ds/1", version_id="v/1")
    client.get_replay_batch("rb/1")
    client.get_replay_task("rt/1")
    client.get_repair_batch("rp/1")
    seen = [c.args for c in client._http.request.call_args_list]
    assert seen == [
        ("GET", "/api/v1/manifests/m%2F1"),
        ("GET", "/api/v1/manifests/m%2F1/diff"),
        ("GET", "/api/v1/regression-check/rc%2F1"),
        ("DELETE", "/api/v1/evaluators/ev%2F1"),
        ("GET", "/api/v1/datasets/ds%2F1"),
        ("GET", "/api/v1/datasets/ds%2F1/versions/v%2F1/export"),
        ("GET", "/api/v1/replay/batches/rb%2F1"),
        ("GET", "/api/v1/replay/tasks/rt%2F1"),
        ("GET", "/api/v1/repair/rp%2F1"),
    ]

    # Read-only repair_preview also retries transient 503 with idempotent=True.
    client._http.request.reset_mock(side_effect=True)
    client._http.request.side_effect = [MagicMock(status_code=500, headers={}), ok]
    assert client.repair_preview("m1", "m2") == {"ok": True}
    assert client._http.request.call_count == 2
