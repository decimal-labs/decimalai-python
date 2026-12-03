"""Run the linked Colab notebooks' actual tools and loops without a model or keys."""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "examples" / "tutorial"
SDKS = ("openai_agents", "openai", "anthropic", "langchain")
QUESTION = "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?"
SAVED = "An older saved prompt says billing will follow up."
ANSWER = "You'd get back **$41.65**.\n\nStart at acme.example/returns."


def notebook(sdk):
    return json.loads((HERE / f"order_support_{sdk}.ipynb").read_text())


def program(sdk):
    return "\n\n".join("".join(cell["source"]) for cell in notebook(sdk)["cells"]
                       if cell["cell_type"] == "code" and "def lookup_order" in "".join(cell["source"]))


def load_program(sdk):
    """Execute the real notebook definitions, substituting only SDK/network objects."""
    source = program(sdk)
    tree = ast.parse(source)
    names = {"ORDERS", "TOOLS", "BY_NAME", "agent"}
    functions = {"lookup_order", "flag_for_billing", "lock_account",
                 "start_account_deletion", "schema", "instructions", "answer"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names for target in node.targets):
            body.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in functions:
            node.decorator_list = []  # call the actual tool body without importing a provider SDK
            body.append(node)

    async def saved_instructions(context, agent):
        return SAVED

    env = {"inspect": inspect, "json": json,
           "support": SimpleNamespace(name="order-support", tools=[], instructions=saved_instructions),
           "Agent": lambda **kwargs: SimpleNamespace(**kwargs)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "notebook program", "exec"), env)
    if sdk == "openai_agents":
        ask_source = next("".join(cell["source"]) for cell in notebook(sdk)["cells"]
                          if cell["cell_type"] == "code" and "async def reply" in "".join(cell["source"]))
        reply = next(node for node in ast.parse(ask_source).body if isinstance(node, ast.AsyncFunctionDef) and node.name == "reply")
        exec(compile(ast.Module(body=[reply], type_ignores=[]), "notebook reply", "exec"), env)
    return env


@pytest.mark.parametrize("sdk", SDKS)
def test_notebook_cells_compile_without_outputs_or_literal_credentials(sdk):
    nb = notebook(sdk)
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        text = "\n".join(line for line in "".join(cell["source"]).splitlines()
                         if not line.lstrip().startswith(("!", "%")))
        compile(text, f"{sdk} cell {index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    assert not re.search(r"dai_sk_[A-Za-z0-9_]{12,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}", json.dumps(nb))


@pytest.mark.parametrize("sdk", SDKS)
def test_actual_notebook_loop_passes_the_saved_prompt_as_it_is_and_returns_the_reply(sdk):
    env = load_program(sdk)
    seen = []

    if sdk == "openai_agents":
        class Runner:
            @staticmethod
            async def run(agent, question):
                seen.append(await agent.instructions(None, agent))
                return SimpleNamespace(final_output=ANSWER)
        env["Runner"] = Runner
        def run():
            return asyncio.run(env["reply"](QUESTION))
    elif sdk == "langchain":
        # The prompt reaches the model through agent_config()'s middleware, not the notebook: the
        # loop's part is to hand create_agent that middleware and the four tools, and send the
        # question as the user's message.
        middleware = object()
        env["support"].middleware = middleware

        def create_agent(model, *, tools, middleware):
            assert [fn.__name__ for fn in tools] == ["lookup_order", "flag_for_billing", "lock_account",
                                                     "start_account_deletion"]
            given = middleware

            def invoke(state):
                assert state == {"messages": [{"role": "user", "content": QUESTION}]}
                if given == [env["support"].middleware]:
                    seen.append(SAVED)
                return {"messages": [SimpleNamespace(text="(a tool call)"), SimpleNamespace(text=ANSWER)]}
            return SimpleNamespace(invoke=invoke)
        env["create_agent"] = create_agent
        def run():
            return env["answer"](QUESTION)
    else:
        system = SAVED if sdk == "openai" else [{"type": "text", "text": SAVED}]
        value = SimpleNamespace(system=system, message={"role": "user", "content": QUESTION},
                                response_tools=[], tools=[], tool_result=lambda call: None)

        class Run:
            def __enter__(self):
                return value
            def __exit__(self, *args):
                return False
        env["support"].run = lambda question: Run()
        if sdk == "openai":
            requests = []
            def create(**kwargs):
                seen.append(kwargs["instructions"])
                requests.append(kwargs)
                items = [SimpleNamespace(type="function_call", name="lookup_order",
                                         arguments=json.dumps({"order_id": "ORD-1001"}), call_id="0")] if len(requests) == 1 else []
                return SimpleNamespace(output=items, output_text=ANSWER)
            env["OpenAI"] = lambda: SimpleNamespace(responses=SimpleNamespace(create=create))
        else:
            def tool_runner(**kwargs):
                seen.append(kwargs["system"])
                return SimpleNamespace(until_done=lambda: SimpleNamespace(content=[SimpleNamespace(type="text", text=ANSWER)]))
            env["client"] = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(tool_runner=tool_runner)))
        def run():
            return env["answer"](QUESTION)

    assert run() == ANSWER
    assert seen  # the actual callback/model loop ran
    for instructions in seen:
        assert instructions in (SAVED, [{"type": "text", "text": SAVED}])


@pytest.mark.parametrize("sdk", SDKS)
def test_tools_report_what_happened_and_an_unknown_order_flags_nothing(sdk):
    env = load_program(sdk)
    assert "electric kettle" in env["lookup_order"]("ORD-1001")
    assert env["lookup_order"]("ORD-9999") == "No order with that id."
    assert env["flag_for_billing"]("ORD-9999", "check") == "No order with that id."
    assert env["flag_for_billing"]("ORD-1002", "check") == "Flagged ORD-1002 for the billing team: check"


@pytest.mark.parametrize("sdk", SDKS)
def test_the_model_is_told_not_to_claim_an_action_and_the_reader_is_pointed_at_the_check(sdk):
    assert "Only describe an action as done after" in program(sdk)
    text = "".join("".join(cell["source"]) for cell in notebook(sdk)["cells"] if cell["cell_type"] == "markdown")
    assert "A model can say it did something without doing it" in text and "/measure-it" in text


@pytest.mark.parametrize("sdk", ("openai", "langchain"))
def test_notebook_can_start_and_skip_with_a_blank_provider_key(sdk, monkeypatch, capsys):
    """OpenAI() and create_agent("openai:...") both raise without OPENAI_API_KEY, so neither may run
    before ask() has checked the key: the program cell defines, and the reply cell says it skipped."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    constructors = []

    def refuse(*args, **kwargs):
        constructors.append(True)
        raise RuntimeError("A provider client cannot be constructed with a blank key")

    env = {"inspect": inspect, "json": json, "os": os, "asyncio": asyncio, "OpenAI": refuse,
           "create_agent": refuse, "tool": lambda fn: fn,
           "agent_config": lambda name, **kwargs: SimpleNamespace(name=name, tools=[], middleware=object())}
    tree = ast.parse(program(sdk))
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=body, type_ignores=[]), "blank-key notebook setup", "exec"), env)
    ask_source = next("".join(cell["source"]) for cell in notebook(sdk)["cells"]
                      if cell["cell_type"] == "code" and "async def ask" in "".join(cell["source"]))
    body = [node for node in ast.parse(ask_source).body if isinstance(node, ast.AsyncFunctionDef)]
    exec(compile(ast.Module(body=body, type_ignores=[]), "blank-key notebook ask", "exec"), env)
    asyncio.run(env["ask"](QUESTION))
    assert "Skipped: no OPENAI_API_KEY" in capsys.readouterr().out
    assert constructors == []


ALL_NOTEBOOKS = (*SDKS, "claude_agent_sdk")
COUNTING = ("openai_agents", "claude_agent_sdk")  # the notebooks that end with Part 5's count


def code_cells(sdk):
    return ["".join(cell["source"]) for cell in notebook(sdk)["cells"] if cell["cell_type"] == "code"]


def run_cell(source, env):
    """Run a code cell in `env` as a notebook does, top-level awaits included."""
    result = eval(compile(source, "notebook cell", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), env)
    if inspect.iscoroutine(result):
        asyncio.run(result)


def test_openai_agents_program_pins_the_tutorial_model():
    """Without model=, the Agents SDK runs its own default model, not the one the tutorial prices."""
    assert load_program("openai_agents")["agent"].model == "gpt-5.4-mini"


@pytest.mark.parametrize("sdk", ALL_NOTEBOOKS)
def test_keys_cell_reads_the_key_alone_however_it_was_pasted(sdk, monkeypatch):
    """Part 3's copy button gives the .env line, DECIMAL_API_KEY=dai_sk_..., and a Colab secret
    holding all of it was sent as the key and refused."""
    keys = next(source for source in code_cells(sdk) if "def secret" in source)
    env = {"os": os}
    body = [node for node in ast.parse(keys).body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=body, type_ignores=[]), "notebook keys", "exec"), env)
    for pasted in ("dai_sk_test", "DECIMAL_API_KEY=dai_sk_test", ' DECIMAL_API_KEY = "dai_sk_test"\n',
                   "'dai_sk_test'", '"DECIMAL_API_KEY=dai_sk_test"'):
        colab = types.ModuleType("google.colab")
        colab.userdata = SimpleNamespace(get={"DECIMAL_API_KEY": pasted}.get)
        monkeypatch.setitem(sys.modules, "google.colab", colab)
        monkeypatch.delenv("DECIMAL_API_KEY", raising=False)
        assert env["secret"]("DECIMAL_API_KEY") == ("dai_sk_test", "Colab secret DECIMAL_API_KEY"), pasted
        monkeypatch.setitem(sys.modules, "google.colab", None)  # the import fails, as outside Colab
        monkeypatch.setenv("DECIMAL_API_KEY", pasted)
        assert env["secret"]("DECIMAL_API_KEY") == ("dai_sk_test", "environment variable DECIMAL_API_KEY"), pasted
    monkeypatch.setenv("DECIMAL_API_KEY", "DECIMAL_API_KEY=")
    assert env["secret"]("DECIMAL_API_KEY") == (None, None)


@pytest.mark.parametrize("sdk", ALL_NOTEBOOKS)
def test_run_all_stops_for_the_fee_change_before_it_counts(sdk):
    """Run all reached Part 5's count before the reader had changed the fee to 5%, so the kettle
    check failed. The count now waits for Enter, and the prompt says what to change."""
    cells = [source for source in code_cells(sdk) if "evaluate_async" in source]
    if sdk not in COUNTING:
        # Nothing is counted, so nothing waits: Run all goes straight through.
        python = "\n".join(line for source in code_cells(sdk) for line in source.splitlines()
                           if not line.lstrip().startswith(("!", "%")))
        called = {node.func.id for node in ast.walk(ast.parse(python))
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        assert not cells and "input" not in called
        return
    events, prompts = [], []

    async def evaluate_async(target, cases, **kwargs):
        events.append("counted")
        return SimpleNamespace(compare=lambda served: "compared")

    def enter(prompt):
        prompts.append(prompt)
        events.append("waited")
        return ""

    def no_input_box(prompt):
        raise EOFError("EOF when reading a line")

    def run_all(keyed, input):
        events.clear()
        env = {"KEYED": keyed, "input": input, "CHECKS": [], "agent": object(), "support": object(),
               "reply": object(), "decimalai": SimpleNamespace(evaluate_async=evaluate_async)}
        for source in cells:
            run_cell(source, env)
        return list(events)

    assert run_all(True, enter) == ["waited", "counted", "counted", "counted"]
    checks = next(source for source in code_cells(sdk) if "CASES = [" in source)
    cases = next(ast.literal_eval(node.value) for node in ast.parse(checks).body
                 if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "CASES")
    kettle = next(case["answer"] for case in cases if case["id"] == "kettle-refund")
    assert "fee to 5%" in prompts[0] and kettle in prompts[0] and prompts[0].rstrip().endswith("press Enter.")
    assert run_all(True, no_input_box) == ["counted"] * 3  # nothing can answer: it counts, never raises
    assert run_all(False, enter) == []  # keyless counts nothing, so it doesn't stop
