"""Lock in: init(crewai=True) ACTIVATES CrewAI instrumentation, or warns.

Deep-audit finding (community tier): init(crewai=True) only installed the
OTEL exporter — but current CrewAI emits no spans to the global
TracerProvider on its own, so a crew.kickoff() produced ZERO traces with
no warning. The fix activates the OpenInference CrewAI instrumentor
against the exporter's provider when importable, and warns loudly when it
isn't (or when activation fails, e.g. an opentelemetry version conflict).

No CrewAI / no openinference install needed — the instrumentor module is
faked in sys.modules; the exporter wiring uses the real opentelemetry-sdk.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

import decimalai
from decimalai.otel import DecimalSpanExporter


@pytest.fixture(autouse=True)
def _reset_sdk(monkeypatch):
    """Known SDK config + a quiet provider-instrumentor loop.

    The provider loop asks decimalai.providers whether the openai /
    anthropic / google SDKs are importable — force "no" so these tests
    don't depend on what happens to be installed in the venv.
    """
    import decimalai._config as cfg
    import decimalai.crewai as crewai_adapter
    import decimalai.providers as providers
    from decimalai._config import DecimalConfig

    saved_config = cfg._config
    saved_client = cfg._client
    # A successful activation registers its provider for decimalai.flush(); a
    # test's provider must not be flushed by every later test in the session.
    saved_providers = list(crewai_adapter._tracer_providers)

    cfg._config = DecimalConfig(
        api_key="dai_sk_test", base_url="http://localhost:8000", enabled=True
    )
    cfg._client = MagicMock()
    cfg._client.register_manifest.return_value = {"manifest_id": "m1"}
    monkeypatch.setattr(providers, "_sdk_present", lambda _mod: False)
    # init(crewai=True) now also registers the skill hook in CrewAI's global
    # hook registry (where crewai is installed). That registry outlives the
    # test, so a hook this test added is taken out again.
    monkeypatch.setattr(
        crewai_adapter, "_skill_loader_installed",
        crewai_adapter._skill_loader_installed,
    )
    hooks_before = _registered_crewai_hooks()
    yield
    if crewai_adapter._skill_hook not in hooks_before:
        _unregister_crewai_skill_hook(crewai_adapter._skill_hook)
    crewai_adapter._tracer_providers[:] = saved_providers
    cfg._config = saved_config
    cfg._client = saved_client


def _registered_crewai_hooks() -> list:
    try:
        from crewai.hooks import get_before_llm_call_hooks
    except ImportError:
        return []
    return list(get_before_llm_call_hooks())


def _unregister_crewai_skill_hook(hook) -> None:
    try:
        from crewai.hooks import unregister_before_llm_call_hook
    except ImportError:
        return
    unregister_before_llm_call_hook(hook)


def _fake_crewai_instrumentor(monkeypatch, instrument_side_effect=None):
    """Inject a fake openinference.instrumentation.crewai into sys.modules."""
    instrumentor = MagicMock(name="CrewAIInstrumentor_instance")
    if instrument_side_effect is not None:
        instrumentor.instrument.side_effect = instrument_side_effect
    instrumentor_cls = MagicMock(return_value=instrumentor)

    mod = types.ModuleType("openinference.instrumentation.crewai")
    mod.CrewAIInstrumentor = instrumentor_cls
    for name in ("openinference", "openinference.instrumentation"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "openinference.instrumentation.crewai", mod)
    return instrumentor


def _decimal_exporters(provider):
    """Pull every DecimalSpanExporter wired onto a provider's processors."""
    active = provider._active_span_processor
    children = getattr(active, "_span_processors", ()) or ()
    return [
        proc.span_exporter
        for proc in children
        if isinstance(getattr(proc, "span_exporter", None), DecimalSpanExporter)
    ]


def test_init_crewai_activates_instrumentor_on_exporter_provider(monkeypatch):
    """init(crewai=True) must call CrewAIInstrumentor().instrument() with the
    SAME TracerProvider the DecimalAI exporter sits on — not just install
    the exporter and hope CrewAI finds it."""
    instrumentor = _fake_crewai_instrumentor(monkeypatch)

    decimalai.init(api_key="dai_sk_test", base_url="http://localhost:8000", crewai=True)

    instrumentor.instrument.assert_called_once()
    provider = instrumentor.instrument.call_args.kwargs["tracer_provider"]
    exporters = _decimal_exporters(provider)
    assert len(exporters) == 1, (
        "The instrumentor was not bound to the provider carrying the "
        f"DecimalSpanExporter (found {len(exporters)} exporters)"
    )


def test_init_crewai_warns_when_instrumentor_missing(monkeypatch, caplog):
    """No openinference-instrumentation-crewai → a loud warning naming the
    consequence (no traces) and the pip install — never a silent no-op."""
    monkeypatch.setitem(sys.modules, "openinference.instrumentation.crewai", None)

    with caplog.at_level("WARNING", logger="decimalai"):
        decimalai.init(
            api_key="dai_sk_test", base_url="http://localhost:8000", crewai=True
        )

    warning = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "WARNING"
    )
    assert "NO CrewAI traces" in warning
    assert "pip install openinference-instrumentation-crewai" in warning


def test_init_crewai_warns_when_activation_fails(monkeypatch, caplog):
    """Activation blowing up (the known opentelemetry version-conflict
    wrinkle) warns and continues — init() must never crash on it."""
    _fake_crewai_instrumentor(
        monkeypatch, instrument_side_effect=RuntimeError("semconv mismatch")
    )

    with caplog.at_level("WARNING", logger="decimalai"):
        decimalai.init(
            api_key="dai_sk_test", base_url="http://localhost:8000", crewai=True
        )

    warning = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "WARNING"
    )
    assert "NO CrewAI traces" in warning
    assert "version conflict" in warning


def _refusing_instrumentor(requirement: str):
    """A REAL OpenTelemetry instrumentor whose supported range no install meets.

    ``BaseInstrumentor.instrument()`` does not raise on a library outside the
    range an instrumentor declares: it logs the conflict on its own logger and
    returns None — exactly what it returns on success. The OpenInference CrewAI
    instrumentor declares ``crewai >= 1.10.1``, so on crewai 1.6.1 (which still
    co-installs with decimalai) it does precisely this. A MagicMock cannot stand
    in here: the refusal is BaseInstrumentor's own behaviour.
    """
    from opentelemetry.instrumentation.instrumentor import BaseInstrumentor

    class Refusing(BaseInstrumentor):
        calls: list = []

        def instrumentation_dependencies(self):
            return (requirement,)

        def _instrument(self, **kwargs):
            type(self).calls.append(kwargs)

        def _uninstrument(self, **kwargs):
            pass

    return Refusing


def _install_crewai_instrumentor_class(monkeypatch, cls):
    mod = types.ModuleType("openinference.instrumentation.crewai")
    mod.CrewAIInstrumentor = cls
    for name in ("openinference", "openinference.instrumentation"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "openinference.instrumentation.crewai", mod)


def test_init_crewai_warns_when_the_instrumentor_refuses_this_crewai(monkeypatch, caplog):
    """A refused activation said "tracing enabled for CrewAI" over a process that
    would capture no CrewAI span at all."""
    refusing = _refusing_instrumentor("crewai >= 999.0")
    _install_crewai_instrumentor_class(monkeypatch, refusing)

    with caplog.at_level("INFO", logger="decimalai"):
        decimalai.init(
            api_key="dai_sk_test", base_url="http://localhost:8000", crewai=True
        )

    assert refusing.calls == [], "the stand-in did not refuse; the test proves nothing"
    messages = [r.getMessage() for r in caplog.records]
    assert not any("tracing enabled for CrewAI" in m for m in messages), messages
    warning = "\n".join(
        r.getMessage() for r in caplog.records if r.levelname == "WARNING"
    )
    assert "NO CrewAI traces" in warning
    assert "crewai >= 999.0" in warning, "the warning must name what was refused"


def test_a_refused_provider_instrumentor_is_not_reported_as_enabled(monkeypatch, caplog):
    """Same refusal, one step later: the provider instrumentor that carries the
    model detail for CrewAI's LLM calls. Reported as enabled — and recorded as
    instrumented, so a later ``init(openai=True)`` would not even try again."""
    import decimalai.providers as providers

    _fake_crewai_instrumentor(monkeypatch)
    refusing = _refusing_instrumentor("openai >= 999.0")
    monkeypatch.setattr(providers, "_sdk_present", lambda mod: mod == "openai")
    monkeypatch.setattr(
        providers, "_load_instrumentor",
        lambda spec: refusing if spec.sdk_module == "openai" else None,
    )
    monkeypatch.setattr(providers, "_instrumented", set())

    with caplog.at_level("INFO", logger="decimalai"):
        decimalai.init(
            api_key="dai_sk_test", base_url="http://localhost:8000", crewai=True
        )

    assert refusing.calls == []
    messages = [r.getMessage() for r in caplog.records]
    assert not any("enabled for openai SDK calls" in m for m in messages), messages
    assert "openai" not in providers._instrumented
    assert any("openai >= 999.0" in m for m in messages)
    # `pip install "crewai[anthropic]"` lands here, with an anthropic its instrumentor calls too
    # old: every run was saved with no model call and $0, and the warning named no way out.
    (warning,) = [m for m in messages if m.startswith("decimalai") and "openai >= 999.0" in m]
    assert "without their model calls, tokens and cost" in warning
    assert "Fix it with: pip install -U openai" in warning


@pytest.mark.parametrize("needs, cure", [
    ("openai >= 999.0", "pip install -U openai"),
    ("openai >= 0.1, < 0.2", None),  # the installed one is too new: upgrading it is no cure
    ("no-such-package >= 1.0", None),
    ("not a requirement", None),
])
def test_the_cure_is_named_only_when_an_upgrade_is_one(needs, cure):
    pytest.importorskip("openai")
    from decimalai.providers import _upgrade_command

    assert _upgrade_command(_refusing_instrumentor(needs)()) == cure


def test_auto_trace_crewai_activates_the_crewai_instrumentor(monkeypatch):
    """``DECIMAL_AUTO_TRACE=crewai`` is a documented value. It mapped to
    ``init(otel=True)`` — the exporter alone, which CrewAI never feeds — so it
    turned on nothing that could produce a CrewAI trace."""
    instrumentor = _fake_crewai_instrumentor(monkeypatch)
    monkeypatch.setenv("DECIMAL_AUTO_TRACE", "crewai")
    monkeypatch.setenv("DECIMAL_API_KEY", "dai_sk_test")
    monkeypatch.setenv("DECIMAL_BASE_URL", "http://localhost:8000")

    decimalai._auto_init_from_env()

    instrumentor.instrument.assert_called_once()
    provider = instrumentor.instrument.call_args.kwargs["tracer_provider"]
    assert len(_decimal_exporters(provider)) == 1
