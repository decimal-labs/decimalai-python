"""Run the tutorial's Colab cells without credentials or model calls."""
from __future__ import annotations

import ast
import asyncio
import getpass
import inspect
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import decimalai

TUTORIAL = Path(__file__).resolve().parents[1] / "examples" / "tutorial"
PROVIDERS = {
    "": "OPENAI_API_KEY",
    "_openai_agents": "OPENAI_API_KEY",
    "_openai": "OPENAI_API_KEY",
    "_anthropic": "ANTHROPIC_API_KEY",
    "_langchain": "OPENAI_API_KEY",
    "_claude_agent_sdk": "ANTHROPIC_API_KEY",
}
SAVED_PROMPT = "Use the saved order-support prompt and skills."
SKILL_TOOL = {"type": "function", "name": "load_skill"}
QUESTION = "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?"
ANSWER = "You'd get back $44.10."
AFTER = "You'd get back $46.55."
EVAL_NOTEBOOKS = {"", "_openai_agents", "_claude_agent_sdk"}


def notebook(suffix):
    return json.loads((TUTORIAL / f"order_support{suffix}.ipynb").read_text())


def code_cells(suffix):
    return {cell["id"]: "".join(cell["source"]) for cell in notebook(suffix)["cells"] if cell["cell_type"] == "code"}


@pytest.mark.parametrize("suffix", PROVIDERS, ids=lambda suffix: suffix.lstrip("_") or "primary")
def test_colab_keeps_setup_visible_and_links_to_each_lesson(suffix):
    nb = notebook(suffix)
    code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert not nb["metadata"].get("colab", {}).get("collapsed_sections")
    for cell in code:
        assert cell["metadata"].get("cellView") != "form"
        assert not cell["metadata"].get("jupyter", {}).get("source_hidden")
        assert cell["execution_count"] is None and cell["outputs"] == []
    cells = code_cells(suffix)
    setup, *program = cells.values()
    assert setup.startswith("%pip install ") and len(setup.splitlines()) == 1
    for source in program:
        compile(source, f"order_support{suffix}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    source = "\n".join(program)
    assert not any(action in source for action in ("wait_for_save", "/api/v1/"))
    assert ("compare-evals" in cells) == (suffix in EVAL_NOTEBOOKS)
    lesson_text = {cell["id"]: "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "markdown"}
    assert "Part 3" in lesson_text["intro"]
    assert ("scoped to a single workspace" in lesson_text["connect-text"]) == (PROVIDERS[suffix] == "ANTHROPIC_API_KEY")
    assert "/see-what-it-did" in lesson_text["part-4"]
    assert "/measure-it" in lesson_text["part-5"]
    if suffix not in EVAL_NOTEBOOKS:
        assert "order_support.ipynb#scrollTo=part-5" in lesson_text["part-5"]
        assert "order_support_claude_agent_sdk.ipynb#scrollTo=part-5" in lesson_text["part-5"]
    assert not re.search(r"dai_sk_[A-Za-z0-9_]{12,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}", json.dumps(nb))


def test_primary_colab_keeps_the_recorded_example_and_points_to_next_lessons():
    primary = notebook("")
    assert code_cells("") == code_cells("_openai_agents")
    markdown = "\n".join("".join(cell["source"]) for cell in primary["cells"] if cell["cell_type"] == "markdown")
    assert "recorded" in markdown.lower() and re.search(r"\$\d+\.\d\d", markdown)
    assert "/see-what-it-did" in markdown and "/measure-it" in markdown


def stub_module(monkeypatch, module_name, **attrs):
    module = ModuleType(module_name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, module_name, module)


def run_cell(source, env):
    result = eval(compile(source, "tutorial cell", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), env)
    if inspect.iscoroutine(result):
        asyncio.run(result)


def test_connect_prompts_only_for_the_missing_runtime_key(monkeypatch):
    monkeypatch.setenv("DECIMAL_API_KEY", " runtime-decimal-key ")
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    entered = {"Paste OPENAI_API_KEY: ": " prompted-openai-key "}
    monkeypatch.setattr(getpass, "getpass", entered.pop)
    run_cell(code_cells("")["connect"], {})

    assert not entered
    assert os.environ["DECIMAL_API_KEY"] == "runtime-decimal-key"
    assert os.environ["OPENAI_API_KEY"] == "prompted-openai-key"


def test_connect_reuses_both_runtime_keys_without_prompting(monkeypatch):
    monkeypatch.setenv("DECIMAL_API_KEY", "runtime-decimal-key")
    monkeypatch.setenv("OPENAI_API_KEY", "runtime-openai-key")
    monkeypatch.setattr(getpass, "getpass", lambda prompt: pytest.fail(f"Unexpected prompt: {prompt}"))
    run_cell(code_cells("")["connect"], {})

    assert os.environ["DECIMAL_API_KEY"] == "runtime-decimal-key"
    assert os.environ["OPENAI_API_KEY"] == "runtime-openai-key"


@pytest.mark.parametrize("suffix, provider", PROVIDERS.items())
def test_connect_prompts_for_both_keys_in_a_fresh_runtime(monkeypatch, capsys, suffix, provider):
    for name in ("DECIMAL_API_KEY", provider):
        monkeypatch.setenv(name, "")
    entered = {"Paste DECIMAL_API_KEY: ": " test-decimal-key ", f"Paste {provider}: ": " test-provider-key "}
    monkeypatch.setattr(getpass, "getpass", entered.pop)
    scope = {}
    run_cell(code_cells(suffix)["connect"], scope)

    assert not entered
    assert os.environ["DECIMAL_API_KEY"] == "test-decimal-key"
    assert os.environ[provider] == "test-provider-key"
    assert scope["AGENT_NAME"] == "order-support"
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("missing", ["DECIMAL_API_KEY", "OPENAI_API_KEY"])
def test_connect_stops_on_blank_input(monkeypatch, missing):
    monkeypatch.setenv("DECIMAL_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    inputs = iter([" "] if missing == "DECIMAL_API_KEY" else ["test-decimal-key", " "])
    monkeypatch.setattr(getpass, "getpass", lambda prompt: next(inputs))
    scope = {}

    with pytest.raises(ValueError, match=rf"^{missing} is required\. Run Connect again"):
        run_cell(code_cells("")["connect"], scope)

    assert "AGENT_NAME" not in scope


def assert_order(data):
    assert "electric kettle" in data.lower() and "$49.00" in data


def stub_openai_agents(monkeypatch, next_answer):
    async def run(agent, question):
        assert question == QUESTION
        assert agent.instructions == SAVED_PROMPT
        order_tool, skill_tool = agent.tools
        assert skill_tool == SKILL_TOOL
        assert_order(order_tool("ORD-1001"))
        return SimpleNamespace(final_output=next_answer())

    config = SimpleNamespace(name="order-support", instructions=SAVED_PROMPT, tools=[SKILL_TOOL])
    stub_module(monkeypatch, "agents", Agent=SimpleNamespace,
                Runner=SimpleNamespace(run=run), function_tool=lambda fn: fn)
    return config


def stub_openai(monkeypatch, next_answer):
    skill_call = SimpleNamespace(type="function_call", name="load_skill", call_id="skill",
                                 arguments='{"name":"acme-returns-policy"}')
    order_call = SimpleNamespace(type="function_call", name="lookup_order", call_id="order",
                                 arguments='{"order_id":"ORD-1001"}')
    skill_result = {"type": "function_call_output", "call_id": "skill", "output": "Acme returns policy."}

    async def atool_result(call):
        return skill_result if call is skill_call else None

    @asynccontextmanager
    async def run(question):
        assert question == QUESTION
        yield SimpleNamespace(message={"role": "user", "content": question}, system=SAVED_PROMPT,
                              response_tools=[SKILL_TOOL], atool_result=atool_result)

    async def create(model, instructions, input, tools):
        assert instructions == SAVED_PROMPT
        order_tool, skill_tool = tools
        assert order_tool["name"] == "lookup_order" and skill_tool == SKILL_TOOL
        if len(input) == 1:
            assert input[0] == {"role": "user", "content": QUESTION}
            return SimpleNamespace(output=[skill_call, order_call])
        assert input[1:4] == [skill_call, order_call, skill_result]
        assert input[4]["call_id"] == "order"
        assert_order(input[4]["output"])
        return SimpleNamespace(output=[], output_text=next_answer())

    stub_module(monkeypatch, "openai", AsyncOpenAI=lambda: SimpleNamespace(responses=SimpleNamespace(create=create)))
    return SimpleNamespace(run=run)


def stub_anthropic(monkeypatch, next_answer):
    @asynccontextmanager
    async def run(question):
        assert question == QUESTION
        yield SimpleNamespace(message={"role": "user", "content": question},
                              system=[{"type": "text", "text": SAVED_PROMPT}], tools=[SKILL_TOOL])

    def tool_runner(model, max_tokens, max_iterations, system, tools, messages):
        order_tool, skill_tool = tools
        assert skill_tool == SKILL_TOOL and system == [{"type": "text", "text": SAVED_PROMPT}]
        assert messages == [{"role": "user", "content": QUESTION}]

        async def until_done():
            assert_order(await order_tool("ORD-1001"))
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=next_answer())])

        return SimpleNamespace(until_done=until_done)

    beta = SimpleNamespace(messages=SimpleNamespace(tool_runner=tool_runner))
    stub_module(monkeypatch, "anthropic", AsyncAnthropic=lambda: SimpleNamespace(beta=beta),
                beta_async_tool=lambda *, name: lambda fn: fn)
    return SimpleNamespace(run=run)


def stub_langchain(monkeypatch, next_answer):
    middleware = object()

    def create_agent(model, tools, **kwargs):
        assert kwargs["middleware"] == [middleware]
        lookup_order, = tools

        async def ainvoke(state):
            assert state == {"messages": [{"role": "user", "content": QUESTION}]}
            assert_order(lookup_order("ORD-1001"))
            return {"messages": [SimpleNamespace(text=next_answer())]}

        return SimpleNamespace(ainvoke=ainvoke)

    stub_module(monkeypatch, "langchain.agents", create_agent=create_agent)
    return SimpleNamespace(middleware=middleware)


def stub_claude(monkeypatch, next_answer):
    class ResultMessage(SimpleNamespace):
        pass

    async def query(*, options):
        assert options.tools == [] and options.setting_sources == [] and options.verbatim_prompts is True
        assert options.allowed_tools == ["mcp__orders__lookup_order"]
        lookup_order, = options.mcp_servers["orders"]
        result = await lookup_order({"order_id": "ORD-1001"})
        assert_order(result["content"][0]["text"])
        yield ResultMessage(result=next_answer())

    @asynccontextmanager
    async def run(question):
        assert question == QUESTION
        yield SimpleNamespace(query=query)

    stub_module(monkeypatch, "claude_agent_sdk", ClaudeAgentOptions=SimpleNamespace, ResultMessage=ResultMessage,
                create_sdk_mcp_server=lambda name, tools: tools, tool=lambda *args: lambda fn: fn)
    return SimpleNamespace(run=run)


@pytest.mark.parametrize(("suffix", "adapter", "stub"), (
    ("", "openai_agents", stub_openai_agents),
    ("_openai", "openai", stub_openai),
    ("_anthropic", "anthropic", stub_anthropic),
    ("_langchain", "langchain", stub_langchain),
    ("_claude_agent_sdk", "claude_agent_sdk", stub_claude),
), ids=("openai-agents", "openai", "anthropic", "langchain", "claude-agent-sdk"))
def test_colab_opens_the_trace_and_reruns_the_same_agent(suffix, adapter, stub, monkeypatch, capsys):
    provider_key = PROVIDERS[suffix]
    keys = {"DECIMAL_API_KEY": "test-decimal-key", provider_key: "test-provider-key"}
    prompts = {f"Paste {name}: ": value for name, value in keys.items()}
    monkeypatch.setattr(getpass, "getpass", prompts.pop)
    replies = iter((ANSWER, AFTER))
    config = stub(monkeypatch, lambda: next(replies))
    connected = []
    flushed = []
    displayed = []

    def agent_config(name):
        assert {key: os.environ[key] for key in keys} == keys
        connected.append(name)
        return config

    stub_module(monkeypatch, f"decimalai.{adapter}", agent_config=agent_config)
    stub_module(monkeypatch, "IPython.display", Markdown=lambda text: text, display=displayed.append)
    monkeypatch.setattr(decimalai, "flush", lambda: flushed.append(True))
    cells = code_cells(suffix)
    env = {}
    # Restore the environment even if the real notebook cell changes it and fails.
    for key in keys:
        monkeypatch.setenv(key, "")
    run_cell(cells["connect"], env)
    env["AGENT_NAME"] = "my order/support"
    for name in ("sample-tool", "agent", "ask", "open-traces", "rerun"):
        run_cell(cells[name], env)
    assert capsys.readouterr().out.strip() == ANSWER
    assert flushed == [True]
    assert displayed == ["[Open your agent’s traces](https://app.decimal.ai/agents/my%20order%2Fsupport/traces)"]

    run_cell(cells["rerun"].replace("FEE_SAVED = False", "FEE_SAVED = True"), env)
    assert capsys.readouterr().out.strip() == f"Before\n{ANSWER}\n\nAfter\n{AFTER}"
    assert flushed == [True, True]
    assert connected == ["my order/support"]
    assert list(replies) == []
    assert "no order" in env["lookup_order"]("ORD-9999").lower()


@pytest.mark.parametrize("suffix", ["", "_claude_agent_sdk"], ids=["openai-agents", "claude-agent-sdk"])
def test_colab_runs_the_same_evaluation_with_and_without_the_skill(suffix, monkeypatch, capsys):
    agent, support = object(), object()
    served = object()
    calls = []

    async def ask(question):
        return AFTER

    async def evaluate(target, cases, **kwargs):
        calls.append((target, cases, kwargs))
        if kwargs.get("exclude_skills"):
            return SimpleNamespace(compare=lambda baseline: "comparison" if baseline is served else "wrong baseline")
        return served

    monkeypatch.setattr(decimalai, "evaluate_async", evaluate)
    cells = code_cells(suffix)
    env = {"agent": agent, "support": support, "ask": ask, "QUESTION": QUESTION}
    run_cell(cells["eval-cases"], env)
    run_cell(cells["compare-evals"], env)
    assert calls == []

    run_cell(cells["compare-evals"].replace("RUN_EVALUATION = False", "RUN_EVALUATION = True"), env)
    checks = [env["gave_the_answer"], env["opened_the_right_skill"]]
    cases = env["cases"]
    assert len(cases) == 4 and cases[0]["input"] == QUESTION
    assert checks[0](SimpleNamespace(case=cases[0], output=AFTER))
    assert not checks[0](SimpleNamespace(case=cases[0], output=ANSWER))
    assert checks[1](SimpleNamespace(skills_loaded=["acme-returns-policy"]))
    assert not checks[1](SimpleNamespace(skills_loaded=[]))
    target = support if suffix else agent
    options = {"evals": checks, "concurrency": 1, **({"run": ask} if suffix else {})}
    assert calls == [(target, cases, options), (target, cases, {**options, "exclude_skills": ["acme-returns-policy"]})]
    assert capsys.readouterr().out.strip() == "comparison"
