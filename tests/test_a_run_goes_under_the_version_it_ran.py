"""A run goes under the version it ran, also while DecimalAI can't store that version.

A run names the version of its agent, so the version has to be stored before the run is sent. When the platform
refuses the version, because it is being restarted say, the run waits on the background sender, which asks again.

What waited used to be the AGENT, not the version. An agent that goes back and forth between two versions, two
models tried side by side for example, had room for one refused version: runs of the other version waited too, and
what had waited was filed under whichever version came last, or was given up with it.

Every integration that registers versions runs the same steps here, through its own framework.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock

import httpx
import pytest

import decimalai
import decimalai._config as cfg
import decimalai.decorators as decorators
from decimalai._client import DecimalAPIError
from decimalai.schema.manifest import ManifestTracker

#: Two models tried side by side, as people compare them.
TRIED = ["model-one", "model-two", "model-one", "model-one", "model-two", "model-one"]


class Platform:
    """Stores versions and runs as DecimalAI does, and stands in for the background sender's thread."""

    def __init__(self) -> None:
        self.refuses: Dict[str, BaseException] = {}  # a model -> what the platform answers to its version
        self.asked: List[str] = []  # the model of every version it was asked to store
        self.runs: List[tuple] = []  # (the model a run used, the version it is filed under)
        self.turned_away: List[Any] = []  # runs that named a version the platform never stored
        self.lost: List[BaseException] = []
        self.waited: List[float] = []
        self._stored: set = set()
        self._queue: List[tuple] = []

    # ── what the SDK calls ──

    def register_manifest(self, snapshot: Any) -> Dict[str, Any]:
        (model,) = {part.schema_json.get("model") or part.schema_json.get("name")
                    for part in snapshot.components if part.component_type == "model"}
        self.asked.append(model)
        if model in self.refuses:
            raise self.refuses[model]
        self._stored.add(f"version of {model}")
        return {"manifest_id": f"version of {model}", "status": "ok"}

    def list_manifests(self, **_: Any) -> Dict[str, Any]:
        return {"manifests": []}

    def ingest_trace(self, run: Any) -> Dict[str, Any]:
        if run.manifest_id not in self._stored:
            self.turned_away.append(run.manifest_id)
            raise RuntimeError("400: manifest_id does not exist")
        self.runs.append((run.llm_calls[0].model_name if run.llm_calls else None, run.manifest_id))
        return {"id": str(run.id)}

    # ── what the tests do ──

    def queue(self, job: Callable, *args: Any) -> bool:
        self._queue.append((job, args))
        return True

    def send(self) -> None:
        """The background sender gets to what is waiting."""
        waiting, self._queue = self._queue, []
        for job, args in waiting:
            try:
                job(*args)
            except RuntimeError as exc:
                self.lost.append(exc)


def connected(here: Any, monkeypatch: Any, tmp_path: Any) -> Any:
    """The SDK, set up to talk to this stand-in."""
    monkeypatch.chdir(tmp_path)  # no skill folders to discover
    monkeypatch.setattr(decorators, "_registered_tools", {})  # none left over from another test
    monkeypatch.setattr(cfg, "_config", cfg.DecimalConfig(
        api_key="dai_sk_test", base_url="http://platform.test", enabled=True))
    monkeypatch.setattr(cfg, "_client", here)
    monkeypatch.setattr(cfg._sender, "submit", here.queue)
    monkeypatch.setattr("time.sleep", here.waited.append)
    monkeypatch.delenv("DECIMAL_AGENT_NAME", raising=False)
    return here


@pytest.fixture
def platform(monkeypatch, tmp_path) -> Platform:
    return connected(Platform(), monkeypatch, tmp_path)


# ── one run of the agent "support" with a given model, in every framework ──────────────────────────


def _start_trace(monkeypatch: Any) -> Callable[[str], None]:
    import decimalai.generic as generic

    monkeypatch.setattr(generic, "_manifest_tracker", ManifestTracker())

    def run(model: str) -> None:
        with decimalai.start_trace(agent_name="support") as trace:
            trace.log_llm_call(model=model, input=[{"role": "user", "content": "Hi"}], output={"content": "Hello"})

    return run


def _langchain(monkeypatch: Any) -> Callable[[str], None]:
    pytest.importorskip("langchain_core")
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    import decimalai.langchain as lc

    for name, value in (("_manifest_tracker", ManifestTracker()), ("_manifest_ids", {}), ("_manifest_hashes", {}),
                        ("_unregistered_agents", set()), ("_seen_agents", {}), ("_manifest_adoption_probed", set()),
                        ("_explicit_manifest_config", None)):
        monkeypatch.setattr(lc, name, value)

    class Offline(BaseChatModel):
        model: str

        @property
        def _llm_type(self) -> str:
            return "offline"

        @property
        def _identifying_params(self) -> Dict[str, Any]:
            return {"model": self.model}

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage("Hello"))])

    def run(model: str) -> None:
        Offline(model=model).invoke("Hi", config={"callbacks": [lc.CallbackHandler(agent_name="support")]})

    return run


def _adk(monkeypatch: Any) -> Callable[[str], None]:
    pytest.importorskip("google.adk")
    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    import decimalai.adk as adk

    for name, value in (("_PluginClass", None), ("_manifest_ids", {}), ("_manifest_trackers", {}),
                        ("_skill_router_singleton", None), ("_live_runs", {})):
        monkeypatch.setattr(adk, name, value)

    class Offline(BaseLlm):
        async def generate_content_async(self, llm_request: Any, stream: bool = False) -> Any:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Hello")]))

    def run(model: str) -> None:
        agent = LlmAgent(name="app_probe", model=Offline(model=model), instruction="Be brief.")
        runner = Runner(app=App(name="app_probe", root_agent=agent,
                                plugins=[adk.DecimalAIPlugin(agent_name="support")]),
                        session_service=InMemorySessionService())

        async def turn() -> None:
            session = await runner.session_service.create_session(app_name="app_probe", user_id="u")
            async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=types.Content(
                    role="user", parts=[types.Part(text="Hi")])):
                pass

        asyncio.run(turn())

    return run


def _llamaindex(monkeypatch: Any) -> Callable[[str], None]:
    pytest.importorskip("llama_index.core")
    from decimalai.llamaindex import DecimalSpanHandler

    handler = DecimalSpanHandler(agent_name="support")
    made: List[None] = []

    class QueryEngine:
        pass

    class OpenAI:
        def __init__(self, model: str = "") -> None:
            self.model = model

    def run(model: str) -> None:
        made.append(None)
        root, call = f"root{len(made)}", f"call{len(made)}"
        handler.new_span(root, None, instance=QueryEngine(), parent_span_id=None)
        handler.new_span(call, None, instance=OpenAI(model), parent_span_id=root)
        handler.prepare_to_exit_span(call, None, instance=OpenAI(model), result="Hello")
        handler.prepare_to_exit_span(root, None, instance=QueryEngine(), result="Hello")

    return run


def _openai_agents(monkeypatch: Any) -> Callable[[str], None]:
    pytest.importorskip("agents")
    from agents import generation_span, trace
    from agents.tracing import get_trace_provider, set_trace_processors

    import decimalai.openai_agents as oa

    for name, value in (("_manifest_tracker", ManifestTracker()), ("_manifest_ids", {}), ("_manifest_hashes", {}),
                        ("_declared", {})):
        monkeypatch.setattr(oa, name, value)
    provider = get_trace_provider()
    before = list(provider._multi_processor._processors)
    processor = oa.DecimalTracingProcessor(agent_name="support")

    def run(model: str) -> None:
        set_trace_processors([processor])
        try:
            with trace("support"):
                with generation_span(input=[{"role": "user", "content": "Hi"}], model=model,
                                     output=[{"role": "assistant", "content": "Hello"}]):
                    pass
        finally:
            set_trace_processors(before)

    return run


def _claude_agent_sdk(monkeypatch: Any) -> Callable[..., None]:
    import decimalai.claude_agent_sdk as cas

    for name, value in (("_manifest_tracker", ManifestTracker()), ("_manifest_ids", {}), ("_manifest_hashes", {})):
        monkeypatch.setattr(cas, name, value)

    # What the SDK reads off these goes by the class's name, as with the real ones.
    SystemMessage, AssistantMessage, ResultMessage, TextBlock, Options = (
        type(name, (), {"__init__": lambda self, **said: self.__dict__.update(said)})
        for name in ("SystemMessage", "AssistantMessage", "ResultMessage", "TextBlock", "ClaudeAgentOptions"))

    def run(model: Any = None) -> None:
        async def messages() -> Any:
            yield SystemMessage(subtype="init", data={"session_id": "s"})
            yield AssistantMessage(content=[TextBlock(text="Hello")], model=model)
            yield ResultMessage(result="Hello", usage={}, total_cost_usd=0.0, session_id="s", is_error=False)

        async def turn() -> None:
            async for _ in cas.trace_stream(messages(), agent_name="support", user_input="Hi",
                                            options=Options(model=model) if model else None):
                pass

        asyncio.run(turn())

    return run


FRAMEWORKS = {
    "start_trace": _start_trace,
    "LangChain": _langchain,
    "Google ADK": _adk,
    "LlamaIndex": _llamaindex,
    "OpenAI Agents": _openai_agents,
    "Claude Agent SDK": _claude_agent_sdk,
}


@pytest.fixture(params=FRAMEWORKS)
def run(request, monkeypatch, platform) -> Callable[[str], None]:
    return FRAMEWORKS[request.param](monkeypatch)


# ── the tests ──────────────────────────────────────────────────────────────────────────────────────


def test_two_models_side_by_side_keep_two_versions(platform, run):
    for model in TRIED:
        run(model)
    platform.send()
    assert platform.runs == [(model, f"version of {model}") for model in TRIED]
    assert platform.waited == []


def test_every_run_of_a_short_outage_arrives_under_its_own_version(platform, run):
    platform.refuses["model-two"] = RuntimeError("no available instance")
    for model in TRIED:
        run(model)
    platform.refuses.clear()
    platform.send()
    assert platform.runs == [(model, f"version of {model}") for model in TRIED]
    assert platform.turned_away == platform.lost == []


def test_a_version_refused_for_good_costs_only_its_own_runs(platform, run):
    platform.refuses["model-two"] = RuntimeError("no available instance")
    for model in TRIED:
        run(model)
    platform.send()
    assert platform.runs == [("model-one", "version of model-one")] * 4
    assert platform.turned_away == [], "a run was spent on a version the platform is sure to refuse"
    assert len(platform.lost) == 2 and all("support" in str(exc) for exc in platform.lost)


def test_the_first_run_that_waited_gets_the_version_stored_for_all(platform, run):
    platform.refuses["model-two"] = RuntimeError("no available instance")
    for _ in range(4):
        run("model-two")
    platform.refuses.clear()
    platform.asked.clear()
    platform.waited.clear()
    platform.send()
    assert platform.runs == [("model-two", "version of model-two")] * 4
    assert platform.asked == ["model-two"], "a version was registered once per run that waited for it"
    assert len(platform.waited) == 1, "a run waited for a version that was already stored"

    run("model-two")
    platform.send()
    assert platform.asked == ["model-two"], "the agent's next run didn't know its version was stored"
    assert len(platform.runs) == 5


@pytest.mark.parametrize("status", [400, 401, 402, 403, 422])
def test_an_answer_that_time_cannot_change_is_not_waited_for(platform, run, status):
    """A wrong key, a used-up plan, a version the platform won't take. There is one sender: while a run waits
    a minute for nothing, every other run of the process waits behind it."""
    platform.refuses["model-two"] = DecimalAPIError(httpx.Response(
        status, json={"detail": "no"}, request=httpx.Request("POST", "http://platform.test/api/v1/manifests")))
    for model in TRIED:
        run(model)
    asked = list(platform.asked)
    platform.waited.clear()
    platform.send()
    assert platform.runs == [("model-one", "version of model-one")] * 4
    assert len(platform.lost) == 2
    assert platform.waited == [] and platform.asked == asked


def test_a_run_that_shows_nothing_of_its_agent_waits_for_the_agents_version(platform, monkeypatch):
    run = _claude_agent_sdk(monkeypatch)
    platform.refuses["model-two"] = RuntimeError("no available instance")
    run("model-two")
    run()
    platform.refuses.clear()
    platform.send()
    assert [version for _, version in platform.runs] == ["version of model-two"] * 2


def test_runs_that_end_at_the_same_moment_keep_their_own_versions(platform, monkeypatch):
    """LangChain runs of one agent end side by side: one has registered its version, the other registers another
    before the first is put together."""
    _langchain(monkeypatch)
    import decimalai.langchain as lc

    handler = lc.CallbackHandler(agent_name="support", auto_send=False)
    ended = []
    for model in ("model-one", "model-two"):
        state = lc._RunState()
        state.agent_hint, state.seen_model, state.own_call = "support", {"provider": "openai", "model": model}, 2
        ended.append(state)
    for state in ended:
        handler._maybe_register_manifest(state)
    assert [handler.build_trace(state).manifest_id for state in ended] == ["version of model-one", "version of model-two"]


def test_runs_that_wait_do_not_fill_the_memory(platform, monkeypatch):
    """A day-long outage: what is kept to register later is one entry per version, and not without end."""
    run = _start_trace(monkeypatch)
    platform.refuses = MagicMock(**{"__contains__.return_value": True,
                                    "__getitem__.return_value": RuntimeError("no available instance")})
    before = len(cfg._refused_versions)
    for number in range(cfg._MOST_REFUSED_VERSIONS + 50):
        with contextlib.suppress(RuntimeError):
            run(f"model-{number}")
    assert len(cfg._refused_versions) <= max(before, cfg._MOST_REFUSED_VERSIONS)
