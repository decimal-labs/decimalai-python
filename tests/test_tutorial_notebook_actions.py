"""Run the linked Colab notebooks' actual tools and loops without a model or keys."""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import inspect
import itertools
import json
import os
import re
import sys
import types
import urllib.parse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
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


# ════════════════════════════════════════════════════════════════════════════
# order_support.ipynb: Parts 3-5 in one notebook. Its hidden first cell is
# examples/tutorial/_order_support_helpers.py, run here against stand-in answers: no network.
# ════════════════════════════════════════════════════════════════════════════

HELPERS = HERE / "_order_support_helpers.py"
REAL_INIT = __import__("decimalai").init  # the `h` fixture stands in for it; one test uses the real one
DAI, OPENAI_KEY, CLAUDE_KEY = "dai_sk_test", "sk-test-openai", "sk-ant-test-claude"
API, APP = "api.decimal.ai", "https://app.decimal.ai"
PROMPT = "You are Acme's order support agent. Look the order up before you answer. You cannot issue refunds."
SAMPLE_SKILLS = ["account-deletion-verification-policy", "acme-returns-policy", "billing-dispute-resolution",
                 "diagnostic-triage-questions"]
MY_SKILLS = SAMPLE_SKILLS + ["sla-breach-response"]


def skill_text(fee):
    return ("# Acme returns and replacements\n\n| Situation | What Acme does |\n|---|---|\n"
            "| Unopened | Free return label, full refund |\n"
            f"| Opened and working | Return allowed, {fee}% restocking fee taken from the refund |\n"
            "| Stopped working or faulty | Free replacement, no need to send it back first |\n")


class FakeClock:
    """Time that moves only when the helpers sleep."""

    def __init__(self):
        self.t = 1000.0
        self.slept = []
        self.start = datetime(2026, 12, 3, 14, 0, 0, tzinfo=timezone.utc)

    def monotonic(self):
        return self.t

    def now(self):
        return self.start + timedelta(seconds=self.t - 1000.0)

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t += seconds

    async def asleep(self, seconds):
        self.sleep(seconds)


class FakeWeb:
    """Stand-in answers by "METHOD host/path"; a list answers in turn and repeats its last."""

    def __init__(self):
        self.routes, self.calls = {}, []

    def on(self, route, *answers):
        self.routes[route] = list(answers)

    def __call__(self, method, url, headers, data, timeout):
        parts = urllib.parse.urlsplit(url)
        call = SimpleNamespace(method=method, url=url, route=f"{method} {parts.netloc}{parts.path}",
                               query=dict(urllib.parse.parse_qsl(parts.query)), headers=headers, timeout=timeout,
                               payload=json.loads(data) if data else None)
        self.calls.append(call)
        answers = self.routes.get(call.route) or next(
            (found for route, found in self.routes.items() if route.endswith("*") and call.route.startswith(route[:-1])),
            None)
        if not answers:
            raise AssertionError(f"no stand-in answer for {call.route}")
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if callable(answer):
            answer = answer(call)
        status, body, *rest = answer
        return status, (rest[0] if rest else {}), json.dumps(body).encode()

    def sent(self, route):
        return [call for call in self.calls if call.route == route]


_loads = itertools.count()


def load_helpers():
    spec = importlib.util.spec_from_file_location(f"_order_support_helpers_{next(_loads)}", HELPERS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def h(monkeypatch):
    """The helpers, outside Colab, with stand-in answers, a fake clock, and the cards they draw kept."""
    module = load_helpers()
    module.web, module.clock, module.cards = FakeWeb(), FakeClock(), []

    def display(card, handle=None):
        module.cards.append(card)
        return handle or len(module.cards)

    monkeypatch.setattr(module, "_http", module.web)
    monkeypatch.setattr(module, "_sleep", module.clock.sleep)
    monkeypatch.setattr(module, "_asleep", module.clock.asleep)
    monkeypatch.setattr(module, "_clock", module.clock.monotonic)
    monkeypatch.setattr(module, "_now", module.clock.now)
    monkeypatch.setattr(module, "_display", display)
    monkeypatch.setattr(module, "_can_ask", lambda: True)
    monkeypatch.setitem(sys.modules, "google.colab", None)  # not Colab
    # connect() hands each key to its SDK, process-wide: kept here instead, not done from a test.
    module.inits, module.openai_keys = [], []
    import decimalai
    monkeypatch.setattr(decimalai, "init", lambda **kwargs: module.inits.append(kwargs))
    try:
        import agents
        monkeypatch.setattr(agents, "set_default_openai_key",
                            lambda key, *args, **kwargs: module.openai_keys.append(key))
    except ImportError:
        pass
    for name in ("DECIMAL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DECIMAL_BASE_URL", "DECIMAL_APP_URL",
                 "DECIMALAI_SKILL_ROUTE_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    return module


def answer_boxes(monkeypatch, *pasted):
    """getpass answers, in order; the prompts it was shown are kept."""
    queue, prompts = list(pasted), []

    def box(prompt):
        prompts.append(prompt)
        return queue.pop(0)

    monkeypatch.setattr("getpass.getpass", box)
    return prompts


def colab_with(monkeypatch, secrets, refused=()):
    class NotebookAccessError(Exception):
        pass

    class SecretNotFoundError(Exception):
        pass

    def get(name):
        if name in refused:
            raise NotebookAccessError(name)
        if name not in secrets:
            raise SecretNotFoundError(name)
        return secrets[name]

    colab = types.ModuleType("google.colab")
    colab.userdata = SimpleNamespace(get=get)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


def the_agent(skills=MY_SKILLS, *, created=False, acme=("copy-1", 2), name="order-support"):
    """Your copy of the agent as DecimalAI answers it: acme-returns-policy is the (skill id, version) it runs."""
    return {"created": created, "agent_id": "agent-1", "agent_name": name, "prompt": PROMPT, "prompt_version": 1,
            "skills": [{"name": skill, "skill_id": acme[0], "version": acme[1]} if skill == "acme-returns-policy"
                       else {"name": skill, "skill_id": "id-" + skill, "version": 1} for skill in skills],
            "journey_id": "journey-1", "workspace_id": "ws-1", "runs": {}}


def reads_of_the_agent(after_copy):
    """GET /tutorial/agent: with no journey, no agent (connect's first read); with the journey, `after_copy`."""
    def answer(call):
        if call.query.get("journey_id") == "journey-1":
            return 200, {"agent": after_copy, "workspace_id": "ws-1", "runs": {}}
        return 200, {"agent": None, "workspace_id": "ws-1", "runs": {}}
    return answer


def the_copy(h, *, fee=10, version=2, created=False, forked=False, skills=MY_SKILLS):
    """Stand-in answers for a reader whose copy has `skills`, and whose acme-returns-policy is at `fee`.
    `forked`: the copy step made the skill's copy just now, so the agent ran the registry's before it."""
    runs = the_agent(skills, acme=("copy-1", version))
    h.web.on(f"GET {API}/api/v1/tutorial/agent", reads_of_the_agent({k: v for k, v in runs.items() if k != "created"}))
    h.web.on(f"POST {API}/api/v1/tutorial/agent", (200, the_agent(
        skills, created=created, acme=("registry-1", 1) if forked else ("copy-1", version))))
    h.web.on(f"POST {API}/api/v1/tutorial/skill-copy", (200, {
        "name": "acme-returns-policy", "skill_id": "copy-1", "version": version, "body": skill_text(fee),
        "copied_from": "registry-1" if forked else "copy-1"}))
    h.web.on(f"POST api.openai.com/v1/responses", (200, {"id": "resp-1"}))
    h.web.on(f"PATCH {API}/api/v1/onboarding/journeys/journey-1", (200, {}))
    versions(h, (version, fee))


def versions(h, *numbered):
    """The copy's versions: (number, fee) pairs, newest last."""
    rows = [{"id": f"version-{n}", "version_number": n, "content_hash": f"hash-{n}", "body_markdown": skill_text(fee),
             "created_at": f"2026-12-03T14:0{n}:00+00:00"} for n, fee in numbered]
    h.web.on(f"GET {API}/api/v1/skills/acme-returns-policy/versions", (200, {"versions": rows[::-1]}))


def sample(h):
    """What anyone can read with no key: the demo agent and the registry's acme-returns-policy."""
    h.web.on(f"GET {API}/api/v1/tutorial/demo", (200, {
        "agent_name": "order-support", "prompt": PROMPT, "prompt_version": 1,
        "skills": [{"name": name, "url": "https://app.decimal.ai/skills/" + name, "version": 1}
                   for name in SAMPLE_SKILLS]}))
    h.web.on(f"GET {API}/api/v1/registry/skills/acme-returns-policy", (200, {
        "body_markdown": skill_text(15), "latest_version_number": 1}))


def connected(h, monkeypatch, **copy):
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    the_copy(h, **copy)
    h.connect()
    return h


def run(question, reply, calls=(("lookup_order", {"order_id": "ORD-1001"}),), trace_id="agents-trace-1"):
    """What Runner.run returns, as far as the helpers read it."""
    items = [SimpleNamespace(type="tool_call_item", raw_item=SimpleNamespace(name=name, arguments=json.dumps(args)))
             for name, args in calls]
    return SimpleNamespace(input=question, final_output=reply, new_items=items,
                           _trace_state=SimpleNamespace(trace_id=trace_id))


def recorded(h, trace_id, question, reply, *, offered=MY_SKILLS, opened=("acme-returns-policy",), version=2,
             seconds=6.2, prompt_version=1):
    """The run's record, as GET /traces lists it and GET /traces/{id} details it."""
    row = {"id": trace_id, "source_type": "production", "user_input_preview": question,
           "final_output_preview": reply[:200], "started_at": "2026-12-03T14:00:01+00:00"}
    detail = {**row, "ended_at": (datetime(2026, 12, 3, 14, 0, 1, tzinfo=timezone.utc)
                                  + timedelta(seconds=seconds)).isoformat(),
              "prompt": {"version": prompt_version, "source": "decimalai"},
              "skills_offered_in_prompt": list(offered), "skills_loaded_by_agent": list(opened),
              "skills_delivered_versions": [{"name": name, "hash": f"hash-{version}", "version_id": f"version-{version}"}
                                            for name in opened]}
    h.web.on(f"GET {API}/api/v1/traces/{trace_id}", (200, detail))
    return row


def listing(h, *rows):
    h.web.on(f"GET {API}/api/v1/traces", (200, {"traces": list(rows)}))


# ── keys ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pasted", ["dai_sk_test", " dai_sk_test\n", "'dai_sk_test'", '"dai_sk_test"',
                                    "DECIMAL_API_KEY=dai_sk_test", 'DECIMAL_API_KEY = "dai_sk_test"',
                                    "export DECIMAL_API_KEY=dai_sk_test", "decimal_api_key=dai_sk_test"])
def test_a_key_is_read_alone_however_it_was_pasted(pasted):
    assert load_helpers().clean(pasted) == "dai_sk_test"


def test_keys_are_told_apart_by_prefix_in_either_box(h, monkeypatch):
    # The OpenAI key goes into the DecimalAI box: it is kept as the model key, and the second box,
    # the one left for the missing key, asks for the DecimalAI key.
    prompts = answer_boxes(monkeypatch, OPENAI_KEY, DAI)
    keys = h._gather_keys()
    assert (keys["decimal"].value, keys["model"].value, keys["model"].kind) == (DAI, OPENAI_KEY, "openai")
    assert len(prompts) == 2 and all("DecimalAI key" in prompt for prompt in prompts)
    prompts = answer_boxes(monkeypatch, DAI, CLAUDE_KEY)
    keys = h._gather_keys()
    assert (keys["decimal"].value, keys["model"].value, keys["model"].kind) == (DAI, CLAUDE_KEY, "anthropic")
    assert prompts == ["Paste your DecimalAI key (Copy key on Part 3 of the tutorial): ",
                       "Paste an OpenAI or Anthropic API key: "]
    assert [h.kind_of(k) for k in (DAI, OPENAI_KEY, CLAUDE_KEY, "abc")] == ["decimal", "openai", "anthropic", None]
    answer_boxes(monkeypatch, DAI, "not-a-key")
    with pytest.raises(h.Stop, match=r"That isn't an OpenAI key \(sk-\.\.\.\) or an Anthropic key"):
        h._gather_keys()


def test_one_box_per_missing_key_and_a_second_key_of_the_same_kind_says_what_is_missing(h, monkeypatch):
    """The DecimalAI key pasted into both boxes: two boxes, never a third, and one sentence."""
    prompts = answer_boxes(monkeypatch, DAI, DAI, CLAUDE_KEY)
    with pytest.raises(h.Stop) as stop:
        h._gather_keys()
    assert len(prompts) == 2
    assert str(stop.value) == ("That was a DecimalAI key, and this notebook still needs an OpenAI key (sk-...) or "
                               "an Anthropic key (sk-ant-...). Copy one, then run this cell again.")
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)  # only the DecimalAI key is missing: one box
    prompts = answer_boxes(monkeypatch, CLAUDE_KEY)
    with pytest.raises(h.Stop, match="still needs your DecimalAI key"):
        h._gather_keys()
    assert prompts == ["Paste your DecimalAI key (Copy key on Part 3 of the tutorial): "]


def test_keys_go_to_each_sdk_directly_so_the_next_connect_asks_again(h, monkeypatch):
    """A key written into the environment was read back by the next connect() before it asked, so
    "copy it again, then run this cell again" ran on the old key. Nothing goes there now."""
    the_copy(h)
    prompts = answer_boxes(monkeypatch, DAI, OPENAI_KEY)
    h.connect()
    assert len(prompts) == 2
    assert not {"DECIMAL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"} & set(os.environ)
    assert h.inits == [{"api_key": DAI, "base_url": "https://api.decimal.ai", "verify": False}]
    assert h.openai_keys == [OPENAI_KEY]
    # The DecimalAI key stopped working: the next connect() asks again, and uses the new one.
    newer = "dai_sk_newer"
    prompts = answer_boxes(monkeypatch, newer, OPENAI_KEY)
    h.connect()
    assert len(prompts) == 2
    assert h.web.calls[-1].headers["Authorization"] == "Bearer " + newer
    assert h.inits[-1]["api_key"] == newer
    assert not {"DECIMAL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"} & set(os.environ)
    for name in ("origins", "_sdk_uses", "_RunClock"):
        assert name not in HELPERS.read_text()


def test_agent_config_in_cell_2_gets_the_key_connect_hands_the_sdk(h, monkeypatch):
    """The real decimalai.init(): agent_config() reads its key from the SDK's own config, which
    connect() set, with nothing in the environment."""
    import decimalai
    import decimalai._config as cfg
    from decimalai import _agent

    for name, value in (("_config", None), ("_client", None)):
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.setattr(decimalai, "_global_client", None, raising=False)
    monkeypatch.setattr(decimalai, "init", REAL_INIT)
    the_copy(h)
    answer_boxes(monkeypatch, DAI, OPENAI_KEY)
    h.connect()
    assert "DECIMAL_API_KEY" not in os.environ
    assert cfg.default_api_key() == DAI and not cfg._keyless()
    assert cfg._get_client().api_key == DAI and cfg._get_config().base_url == "https://api.decimal.ai"
    called = []
    monkeypatch.setattr(decimalai, "init", lambda **kwargs: called.append(kwargs))
    _agent._ensure_initialized()  # what agent_config() runs first: nothing to do, the key is there
    assert called == []


def test_a_key_that_fails_says_where_it_came_from(h, monkeypatch):
    h.web.on(f"GET {API}/api/v1/tutorial/agent", (401, {"detail": "Invalid API key"}))
    colab_with(monkeypatch, {"DECIMAL_API_KEY": "DECIMAL_API_KEY=" + DAI, "OPENAI_API_KEY": OPENAI_KEY})
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == ("The key in your Colab secret DECIMAL_API_KEY didn't work. Update or delete that "
                               "secret, then run this cell again.")
    assert h.web.calls[0].headers["Authorization"] == "Bearer " + DAI  # the prefix was dropped
    monkeypatch.setitem(sys.modules, "google.colab", None)
    answer_boxes(monkeypatch, DAI, OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == ("The DecimalAI key you pasted didn't work. Copy it again on Part 3 (Copy key), "
                               "then run this cell again.")
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert "environment variable DECIMAL_API_KEY didn't work" in str(stop.value)


def test_colab_secrets_come_first_and_a_refused_one_falls_back_to_a_box(h, monkeypatch, capsys):
    monkeypatch.setenv("DECIMAL_API_KEY", "dai_sk_from_env")
    colab_with(monkeypatch, {"DECIMAL_API_KEY": DAI}, refused=("OPENAI_API_KEY",))
    prompts = answer_boxes(monkeypatch, OPENAI_KEY)
    keys = h._gather_keys()
    assert (keys["decimal"].value, keys["decimal"].source) == (DAI, "secret")
    assert (keys["model"].value, keys["model"].source) == (OPENAI_KEY, "pasted")
    assert prompts == ["Paste an OpenAI or Anthropic API key: "]
    assert "isn't allowed to read your Colab secret OPENAI_API_KEY" in capsys.readouterr().out


def test_with_no_key_and_nothing_to_ask_it_says_what_to_set(h, monkeypatch):
    monkeypatch.setattr(h, "_can_ask", lambda: False)
    with pytest.raises(h.Stop, match="Set DECIMAL_API_KEY in the environment"):
        h._gather_keys()
    answer_boxes(monkeypatch, "")
    monkeypatch.setattr(h, "_can_ask", lambda: True)
    with pytest.raises(h.Stop, match="No DecimalAI key"):
        h._gather_keys()


def test_stop_is_one_red_line_not_a_traceback():
    stop = load_helpers().Stop("Run this cell again once you've saved.")
    assert stop._render_traceback_() == ["\x1b[1;31mRun this cell again once you've saved.\x1b[0m"]


# ── 1 · Connect ──────────────────────────────────────────────────────────────

def test_connect_card_contrasts_your_copy_with_the_public_sample(h, monkeypatch):
    sample(h)
    h._show_sample()
    connected(h, monkeypatch)
    card = h.cards[-1]
    assert card.title == "✓ Connected" and card.tone == "ok"
    assert card.text().splitlines()[1:] == [
        "order-support, your copy · prompt v1",
        "5 skills, including acme-returns-policy (your copy, skill v2: 10% fee)",
        "Compared with the public sample: your fee is 10% (the sample's is 15%); sla-breach-response is added.",
        "gpt-5.4-mini on your OpenAI key · key works · about 5¢ for this notebook",
        "Open order-support in DecimalAI ↗ https://app.decimal.ai/agents/order-support?workspace=ws-1&ref=notebook",
    ]
    # The same calls Part 1's page makes, with your key; the copy's journey on the skill copy.
    made = h.web.sent(f"POST {API}/api/v1/tutorial/agent")[0]
    assert made.payload == {"confirmed_workspace_id": "ws-1", "agent_name": "order-support", "reuse_existing": False}
    assert h.web.sent(f"POST {API}/api/v1/tutorial/skill-copy")[0].payload == {
        "skill_name": "acme-returns-policy", "journey_id": "journey-1"}
    for call in h.web.calls:
        assert call.headers["User-Agent"] == "decimalai-tutorial-notebook" and call.timeout
    assert all(call.headers.get("Authorization") == "Bearer " + DAI for call in h.web.calls if API in call.url
               and "/tutorial/demo" not in call.url and "/registry/" not in call.url)
    # What the cells below use, and Part 3 saved as the Part reached.
    assert (h.AGENT, h.MODEL, h.PROVIDER, h.COUNT_COST, h.CONCURRENCY) == (
        "order-support", "gpt-5.4-mini", "OpenAI", "about 4¢", 4)
    assert h.inits == [{"api_key": DAI, "base_url": "https://api.decimal.ai", "verify": False}]
    assert h.openai_keys == [OPENAI_KEY]
    assert h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1")[0].payload == {"lesson": "build-it"}
    assert h.web.sent(f"POST api.openai.com/v1/responses")[0].payload["model"] == "gpt-5.4-mini"


def test_connect_says_what_it_made_for_a_reader_who_skipped_part_1(h, monkeypatch):
    connected(h, monkeypatch, fee=15, version=1, created=True, forked=True, skills=SAMPLE_SKILLS)
    text = h.cards[-1].text()
    assert "4 skills, including acme-returns-policy (your copy, skill v1: 15% fee)" in text
    assert "Made your copy of order-support just now: it starts as the sample." in text
    assert "Made your copy of acme-returns-policy just now, so its fee is yours to change." in text


def test_connect_stops_when_your_agent_runs_the_public_skill_not_your_copy(h, monkeypatch):
    """Seen 2026-12-04 in a second workspace: DecimalAI handed back the organization's copy (v14) while
    that workspace's agent kept the public skill (v1), and connect() called v14 "your copy", so no fee
    change in the notebook ever changed an answer. It reads the agent after the copy step and says so."""
    the_copy(h, version=14)
    h.web.on(f"POST {API}/api/v1/tutorial/agent", (200, the_agent(name="order-support-2", created=True,
                                                                  acme=("registry-1", 1))))
    h.web.on(f"GET {API}/api/v1/tutorial/agent", reads_of_the_agent(the_agent(name="order-support-2",
                                                                              acme=("registry-1", 1))))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect("order-support-2")
    assert str(stop.value) == (
        "Your order-support-2 runs the public acme-returns-policy (skill v1), not your copy (v14), so a fee you "
        "change here wouldn't change its answers. Put your copy in its place on order-support-2's page in "
        "DecimalAI, then run this cell again: " + APP + "/agents/order-support-2?workspace=ws-1&ref=notebook")
    assert h.web.sent(f"GET {API}/api/v1/tutorial/agent")[-1].query == {"journey_id": "journey-1"}
    assert not h.web.sent("POST api.openai.com/v1/responses") and "key" not in h._STATE  # nothing after it ran


def test_connect_names_the_skill_version_your_agent_runs(h, monkeypatch):
    """The version in the card is the one DecimalAI serves your agent, read after the copy step."""
    the_copy(h, version=3)
    h.web.on(f"GET {API}/api/v1/tutorial/agent", reads_of_the_agent(the_agent(acme=("copy-1", 2))))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    h.connect()
    assert "5 skills, including acme-returns-policy (your copy, skill v2: 10% fee)" in h.cards[-1].text()
    assert h._STATE["copy"]["version"] == h._STATE["baseline"]["version"] == 2


def test_decimalais_refusal_of_a_copy_your_agent_wouldnt_run_is_its_own_sentence(h, monkeypatch):
    said = ("order-support is set to keep the original acme-returns-policy (a pinned version, or your copy has "
            "another name), so it wouldn't run your copy. Change that on order-support's page in DecimalAI, "
            "then try again.")
    the_copy(h)
    h.web.on(f"POST {API}/api/v1/tutorial/skill-copy", (409, {"detail": {"code": "tutorial_copy_not_served",
                                                                         "message": said}}))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == said


VERSIONS_PAGE = f"{APP}/agents/%s/versions?workspace=ws-1&ref=notebook"


@pytest.mark.parametrize("status, detail, journey_agent, says", [
    # A clash: connect("order-support-2") works, because DecimalAI's progress record has no agent
    # yet. Part 1's reuse refuses an agent with no prompt or skills, so it isn't suggested.
    (409, {"code": "tutorial_agent_exists", "message": 'An agent named "order-support" already exists.'}, None,
     'You already have an agent called order-support, and it isn\'t the tutorial\'s copy. Run '
     'connect("order-support-2") to make the copy under that name.'),
    (409, {"code": "tutorial_agent_name_unavailable", "message": "That agent name is unavailable."}, None,
     'The name order-support is taken in your organization. Run connect("order-support-2") to use another name.'),
    # Your copy lost its prompt or skills: DecimalAI answers with the agent your progress follows
    # whatever the name, so another name can't help. Rolling the copy back does: its versions page.
    (503, {"code": "demo_unavailable", "message": "The demo agent is not set up right now. Please try again later."},
     "order-support",
     "Your copy, order-support, has lost its saved prompt or its skills, so DecimalAI can't serve it. On its "
     "versions page, roll it back to a version that has them, then run this cell again: "
     + VERSIONS_PAGE % "order-support"),
    (503, {"code": "demo_unavailable", "message": "The demo agent is not set up right now. Please try again later."},
     "order-support-2",
     "Your copy, order-support-2, has lost its saved prompt or its skills, so DecimalAI can't serve it. On its "
     "versions page, roll it back to a version that has them, then run this cell again: "
     + VERSIONS_PAGE % "order-support-2"),
    (503, {"code": "demo_unavailable", "message": "The tutorial's skills are not available right now."}, None,
     "DecimalAI couldn't make your copy just now. Run this cell again in a minute."),
])
def test_a_name_clash_or_an_empty_agent_is_one_plain_sentence(h, monkeypatch, status, detail, journey_agent, says):
    sample(h)
    h._show_sample()  # the public sample is up, so a 503 about the demo agent is about yours
    the_copy(h)
    h.web.on(f"POST {API}/api/v1/tutorial/agent", (status, {"detail": detail}))
    h.web.on(f"GET {API}/api/v1/onboarding", (200, {"enabled": True, "journey": {
        "path": "tutorial", "agent": {"id": "agent-1", "name": journey_agent, "status": "ready"}}}))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == says
    assert "Part 1 can reuse" not in str(stop.value)
    assert not h.web.sent("POST api.openai.com/v1/responses")  # stopped before the model check


# The plan's agent limit, as DecimalAI answers it (backend billing_service.AgentLimitReached).
AGENT_LIMIT = ("This account has 5 agents, the most the free plan allows, so a new agent name is not recorded. "
               "Your existing agents keep working. Delete an agent you no longer use (its page → Manage → Delete…), "
               "or upgrade at https://app.decimal.ai/settings/billing.")


@pytest.mark.parametrize("answer, says", [
    ((402, {"detail": {"error": "agent_limit_reached", "current": 5, "limit": 5, "plan": "free",
                       "message": AGENT_LIMIT}, "code": "HTTP_402", "request_id": "r-1"}), AGENT_LIMIT),
    ((404, {"detail": "Workspace not found in this scope", "code": "HTTP_404"}), "Workspace not found in this scope."),
    ((422, {"detail": "Request validation failed", "code": "validation_error"}), "Request validation failed."),
    ((400, {"code": "HTTP_400"}), "DecimalAI refused this (400)."),
    ((403, {"detail": "A workspace editor is required to save a tutorial copy."}),
     "That DecimalAI key can't make changes in its team. Use the tutorial's key: Copy key on Part 3."),
    ((500, {"detail": "Internal Server Error"}),
     "DecimalAI didn't answer as expected (500). Run this cell again in a minute."),
    ((429, {"detail": "Too many requests"}, {"Retry-After": "1"}),
     "DecimalAI is busy right now. Run this cell again in a minute."),
])
def test_a_4xx_says_decimalais_own_sentence_and_only_5xx_says_try_again_in_a_minute(h, monkeypatch, answer, says):
    the_copy(h)
    h.web.on(f"POST {API}/api/v1/tutorial/agent", answer)
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == says


def test_a_decimalai_that_never_answers_says_so_and_a_slow_one_says_it_is_still_waiting(h, monkeypatch, capsys):
    the_copy(h)
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)

    def timed_out(call):
        raise TimeoutError("The read operation timed out")
    # Slow twice, then an answer: one line says it is still waiting, however many tries it takes.
    h.web.on(f"GET {API}/api/v1/tutorial/agent", timed_out, (524, {}),
             (200, {"agent": None, "workspace_id": "ws-1", "runs": {}}))
    h.web.on(f"POST {API}/api/v1/tutorial/agent", (520, {}), (200, {
        "created": False, "agent_id": "agent-1", "agent_name": "order-support", "prompt": PROMPT, "prompt_version": 1,
        "skills": [{"name": name, "skill_id": "id-" + name, "version": 1} for name in MY_SKILLS],
        "journey_id": "journey-1", "workspace_id": "ws-1", "runs": {}}))
    h.connect()
    out = capsys.readouterr().out
    assert out.count("Still waiting for DecimalAI…") == 1 and h.cards[-1].title == "✓ Connected"
    # Never an answer: the timeout, in one sentence.
    h.web.on(f"GET {API}/api/v1/tutorial/agent", timed_out)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == ("Couldn't reach DecimalAI from here (The read operation timed out). "
                               "Run this cell again in a minute.")
    assert capsys.readouterr().out.count("Still waiting for DecimalAI…") == 1


def test_an_openai_account_with_no_credit_is_one_sentence(h, monkeypatch):
    the_copy(h)
    h.web.on("POST api.openai.com/v1/responses", (429, {"error": {
        "message": "You exceeded your current quota.", "type": "insufficient_quota", "code": "insufficient_quota"}}))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    with pytest.raises(h.Stop) as stop:
        h.connect()
    assert str(stop.value) == ("Your OpenAI account has no credit yet. Add some at platform.openai.com, "
                               "then run this cell again.")
    assert len(h.web.sent("POST api.openai.com/v1/responses")) == 1  # no waiting on a quota answer
    h.web.on("POST api.openai.com/v1/responses", (401, {"error": {"message": "Incorrect API key"}}))
    with pytest.raises(h.Stop, match="The key in your environment variable OPENAI_API_KEY didn't work"):
        h.connect()


def test_an_anthropic_key_runs_claude_haiku_on_the_same_agent(h, monkeypatch):
    the_copy(h)
    made = []
    monkeypatch.setattr(h, "_claude_model", lambda key: made.append(key.value) or "litellm-model")
    h.web.on("POST api.anthropic.com/v1/messages", (200, {"id": "msg-1"}))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("ANTHROPIC_API_KEY", CLAUDE_KEY)
    h.connect()
    check = h.web.sent("POST api.anthropic.com/v1/messages")[0]
    assert check.headers["x-api-key"] == CLAUDE_KEY and check.payload["model"] == "claude-haiku-5-5"
    assert made == [CLAUDE_KEY] and (h.MODEL, h.PROVIDER) == ("litellm-model", "Anthropic")
    assert "Claude Haiku on your Anthropic key · key works · about 2¢ for this notebook" in h.cards[-1].text()
    assert not h.web.sent("POST api.openai.com/v1/responses")
    h.web.on("POST api.anthropic.com/v1/messages", (400, {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}}))
    with pytest.raises(h.Stop, match="Your Anthropic account has no credit yet. Add some at console.anthropic.com"):
        h.connect()
    h.web.on("POST api.anthropic.com/v1/messages", (200, {"id": "msg-1"}))
    monkeypatch.setattr(h, "ANTHROPIC_ROUTE", False)
    with pytest.raises(h.Stop, match="runs on an OpenAI key for now"):
        h.connect()


def test_the_claude_model_is_litellms_on_claude_haiku_and_asks_again_after_a_rate_limit(h, monkeypatch):
    """The real _claude_model, with the install and LiteLLM itself stood in. Each call carries
    LiteLLM's own retry settings: rate limits and timeouts are asked again, anything else (a bad key,
    no credit) fails at once. LiteLLM retries only with tenacity installed, so it is pinned too."""
    agents = pytest.importorskip("agents")
    installs = []
    monkeypatch.setattr(h, "_install", lambda pins, what: installs.append(pins))
    calls = []

    class LitellmModel:  # LitellmModel's constructor and get_response, as openai-agents 0.23.1 has them
        def __init__(self, model, base_url=None, api_key=None, should_replay_reasoning_content=None):
            self.model, self.base_url, self.api_key = model, base_url, api_key

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                               handoffs, tracing, previous_response_id=None, conversation_id=None, prompt=None):
            calls.append(model_settings.extra_args)
            return "a response"

    litellm_model = types.ModuleType("agents.extensions.models.litellm_model")
    litellm_model.LitellmModel = LitellmModel
    monkeypatch.setitem(sys.modules, "agents.extensions.models.litellm_model", litellm_model)
    monkeypatch.setitem(sys.modules, "litellm", types.ModuleType("litellm"))
    key = h.Key(CLAUDE_KEY, "pasted", None, "anthropic")
    model = h._claude_model(key)
    assert isinstance(model, LitellmModel)
    assert (model.model, model.api_key) == ("anthropic/claude-haiku-5-5", CLAUDE_KEY)
    # As the runner calls it, by name, with the agent's settings (none of its own here).
    answer = asyncio.run(model.get_response(
        system_instructions="Be helpful.", input="Hi", model_settings=agents.ModelSettings(), tools=[],
        output_schema=None, handoffs=[], tracing=None, previous_response_id=None, conversation_id=None, prompt=None))
    assert answer == "a response"
    assert calls == [{"num_retries": 0, "retry_policy": {"RateLimitErrorRetries": 6, "TimeoutErrorRetries": 2}}]
    # An agent's own extra_args are kept beside them.
    asyncio.run(model.get_response("Be helpful.", "Hi", agents.ModelSettings(extra_args={"user": "u-1"}),
                                   [], None, [], None))
    assert calls[-1] == {"user": "u-1", "num_retries": 0,
                         "retry_policy": {"RateLimitErrorRetries": 6, "TimeoutErrorRetries": 2}}
    assert installs == [h.CLAUDE_PINS]
    assert {"litellm==1.112.1", "tenacity==9.2.1"} <= set(h.CLAUDE_PINS)
    assert all("==" in pin for pin in h.CLAUDE_PINS + h.PINS)  # exact versions only


def test_on_claude_the_count_runs_one_at_a_time(h, monkeypatch):
    """A new Anthropic account allows about 50 requests a minute, and the count makes about 50 model
    calls: on Claude, connect() sets CONCURRENCY to 1, and the visible count cell passes it by name."""
    the_copy(h)
    monkeypatch.setattr(h, "_claude_model", lambda key: "litellm-model")
    h.web.on("POST api.anthropic.com/v1/messages", (200, {"id": "msg-1"}))
    monkeypatch.setenv("DECIMAL_API_KEY", DAI)
    monkeypatch.setenv("ANTHROPIC_API_KEY", CLAUDE_KEY)
    h.connect()
    assert (h.PROVIDER, h.CONCURRENCY) == ("Anthropic", 1)
    build, _nb = build_order_support()
    count = build.ORDER_SUPPORT_CODE["count-it"]
    assert count.count("concurrency=CONCURRENCY") == 2 and count.count("evaluate_async(") == 2


def test_a_slow_decimalai_is_asked_again_twice_then_says_it_couldnt_reach_it(h):
    """The edge's 520/524 and a read that times out are both DecimalAI being slow: ask again."""
    def timed_out(call):
        raise TimeoutError("The read operation timed out")
    h.web.on(f"GET {API}/api/v1/tutorial/demo", timed_out, (520, {"title": "Error 520"}), (200, {"agent_name": "order-support"}))
    assert h._api("GET", "/api/v1/tutorial/demo") == {"agent_name": "order-support"}
    assert len(h.web.calls) == 3 and h.clock.slept == [2.0, 2.0]
    # A try still waiting at 15 s is sent again, not waited out: on 2026-12-03 the slow ones were stuck
    # on the way to DecimalAI, which had answered everything it got in under 6 s.
    assert h.web.calls[0].timeout == h.DECIMALAI_TIMEOUT == 15

    h.web.calls.clear()
    h.web.on(f"GET {API}/api/v1/tutorial/agent", timed_out)
    with pytest.raises(h.ApiError) as raised:
        h._api("GET", "/api/v1/tutorial/agent")
    assert raised.value.status is None and "timed out" in raised.value.message and len(h.web.calls) == 3


def test_a_503_is_an_answer_not_slowness_and_is_not_asked_again(h):
    h.web.on(f"GET {API}/api/v1/tutorial/agent", (503, {"code": "demo_unavailable", "detail": "not set up"}))
    with pytest.raises(h.ApiError) as raised:
        h._api("GET", "/api/v1/tutorial/agent")
    assert raised.value.status == 503 and len(h.web.calls) == 1


def test_decimalai_requests_wait_out_a_429(h):
    h.web.on(f"GET {API}/api/v1/tutorial/demo",
             (429, {"detail": "Too many requests", "plan": "free"}, {"Retry-After": "2"}),
             (429, {"detail": "Too many requests", "plan": "free"}, {"retry-after": "1"}),
             (200, {"agent_name": "order-support"}))
    assert h._api("GET", "/api/v1/tutorial/demo") == {"agent_name": "order-support"}
    assert h.clock.slept == [2.0, 1.0] and len(h.web.calls) == 3


# ── money ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply, fee, amount", [
    ("You'd get back **$44.10**.", 10, "44.10"),
    ("$49.00 minus the $4.90 restocking fee leaves $44.10.", 10, "44.10"),
    ("$49.00 minus the $4.90 restocking fee leaves $44.10.", None, "44.10"),  # the fee unknown
    ("With the 5% fee you get $46.55 back.", 5, "46.55"),
    ("You paid $49.00 and get the full amount back.", 10, None),
    ("Returns are allowed within 30 days.", 10, None),
    # Only the fee stated: it is not the refund, and with nothing else, no amount was stated.
    ("Opened items have a 10% restocking fee ($4.90) taken from the refund.", 10, None),
    ("A 15% restocking fee of $7.35 applies to opened items.", 15, None),
    ("A 10% restocking fee ($4.90) comes off, so you'd get $44.10 back.", 10, "44.10"),
])
def test_the_refund_is_read_from_the_reply(reply, fee, amount):
    helpers = load_helpers()
    found = helpers.refund_amount(reply, None if fee is None else Decimal(fee))
    assert found == (None if amount is None else Decimal(amount))


def test_the_kettle_refund_is_worked_out_from_the_fee_not_written_down():
    helpers = load_helpers()
    price = helpers.order_price("ORD-1001")
    assert [helpers.money(helpers.refund(price, Decimal(fee))) for fee in (15, 10, 5)] == ["$41.65", "$44.10", "$46.55"]
    assert helpers.parse_fee(skill_text(10)) == Decimal(10) and helpers.parse_fee("no fee here") is None
    source = HELPERS.read_text()
    for figure in ("41.65", "44.10", "46.55"):
        assert figure not in source


# ── 3 · Ask it: one run's record, and its link ──────────────────────────────

REPLY = "You'd get back **$44.10** ($49.00 minus a 10% restocking fee). Start at acme.example/returns."


def test_a_run_card_shows_its_record_and_links_that_exact_run(h, monkeypatch):
    connected(h, monkeypatch)
    listing(h, recorded(h, "trace-1", h.KETTLE, REPLY))
    before = run(h.KETTLE, REPLY, calls=(("lookup_order", {"order_id": "ORD-1001"}),
                                        ("load_skill", {"name": "acme-returns-policy"})))
    assert h.show(before) is None
    card = h.cards[-1]
    lines = card.text().splitlines()
    assert lines[0] == "  | Q: " + h.KETTLE
    assert ("Recorded by DecimalAI · 6.2 s · prompt v1 · 5 skills offered · opened acme-returns-policy (skill v2) · "
            "called lookup_order(ORD-1001)") in lines
    link = f"{APP}/agents/order-support?trace=trace-1&workspace=ws-1&ref=notebook"
    assert "Open this run in your dashboard ↗ " + link in lines
    assert "<b>$44.10</b>" in card._repr_html_()
    # Runs that started from 5 minutes before show() first saw this one: the SDK stamps a record's
    # start when Runner.run starts, and show() runs as soon as it ends. No run clock of its own.
    query = h.web.sent(f"GET {API}/api/v1/traces")[0].query
    assert query == {"agent_name": "order-support", "limit": "20", "sort": "-started_at",
                     "started_at_from": (h.clock.now() - timedelta(minutes=5)).isoformat(timespec="seconds")}


def test_a_shown_fee_alone_is_not_read_as_the_refund(h, monkeypatch):
    connected(h, monkeypatch)
    reply = "Opened items have a 10% restocking fee ($4.90), taken from what you paid."
    listing(h, recorded(h, "trace-1", h.KETTLE, reply))
    h.show(run(h.KETTLE, reply))
    text, page = h.cards[-1].text(), h.cards[-1]._repr_html_()
    assert "The model didn't state the amount: the reply is shown as written." in text
    assert "<b>$4.90</b>" not in page


def test_a_run_whose_details_come_late_is_waited_for_and_never_drawn_without_its_skills(h, monkeypatch):
    """The run list has no skills or versions. A details read that failed made the record from the
    list and kept it, so a fine run said "DecimalAI's skills didn't arrive"."""
    connected(h, monkeypatch)
    row = recorded(h, "trace-1", h.KETTLE, REPLY)
    detail = h.web.routes[f"GET {API}/api/v1/traces/trace-1"][0]
    h.web.on(f"GET {API}/api/v1/traces/trace-1", (500, {"detail": "busy"}), (404, {"detail": "Trace not found"}),
             detail)
    listing(h, row)
    before = run(h.KETTLE, REPLY)
    h.show(before)
    text = h.cards[-1].text()
    assert h.cards[-1].tone == "ok" and "5 skills offered · opened acme-returns-policy (skill v2)" in text
    assert "skills didn't arrive" not in text
    assert len(h.web.sent(f"GET {API}/api/v1/traces/trace-1")) == 3


def test_a_run_whose_details_never_come_says_so_and_keeps_nothing(h, monkeypatch):
    connected(h, monkeypatch)
    row = recorded(h, "trace-1", h.KETTLE, REPLY)
    detail = h.web.routes[f"GET {API}/api/v1/traces/trace-1"][0]
    h.web.on(f"GET {API}/api/v1/traces/trace-1", (500, {"detail": "busy"}))
    listing(h, row)
    before = run(h.KETTLE, REPLY)
    started = h.clock.t
    h.show(before)
    assert 30 <= h.clock.t - started <= 31
    text = h.cards[-1].text()
    assert h.cards[-1].tone == "warn" and "DecimalAI hasn't shown this run's record yet." in text
    assert "skills didn't arrive" not in text and not h._STATE["records"]
    # Later the details come: the same run is read again, and this time kept.
    h.web.on(f"GET {API}/api/v1/traces/trace-1", detail)
    h.show(before)
    assert "5 skills offered" in h.cards[-1].text() and len(h._STATE["records"]) == 1


def test_a_reply_with_no_amount_is_shown_as_written(h, monkeypatch):
    connected(h, monkeypatch)
    reply = "You can return it within 30 days; a restocking fee applies."
    listing(h, recorded(h, "trace-1", h.KETTLE, reply))
    h.show(run(h.KETTLE, reply))
    text = h.cards[-1].text()
    assert "  | " + reply in text and "The model didn't state the amount: the reply is shown as written." in text


def test_a_record_not_found_in_30_seconds_links_the_runs_page(h, monkeypatch):
    connected(h, monkeypatch)
    listing(h)  # nothing yet
    started = h.clock.t
    h.show(run(h.KETTLE, REPLY))
    assert 30 <= h.clock.t - started <= 31  # polled for about 30 seconds (DecimalAI can be slow), then stopped
    text = h.cards[-1].text()
    assert ("DecimalAI hasn't shown this run's record yet. Open your runs ↗ "
            f"{APP}/agents/order-support/traces?workspace=ws-1&ref=notebook: it appears there within a minute.") in text


def test_a_run_offered_no_skills_says_so_and_draws_no_card(h, monkeypatch):
    connected(h, monkeypatch)
    listing(h, recorded(h, "trace-1", h.KETTLE, REPLY, offered=(), opened=()))
    h.show(run(h.KETTLE, REPLY))
    card = h.cards[-1]
    assert card.tone == "error" and card.text() == ("DecimalAI's skills didn't arrive in time for this run. "
                                                   "Run this cell again.")


# ── 4 · What DecimalAI recorded ─────────────────────────────────────────────

def test_two_runs_side_by_side_show_what_each_was_offered_and_opened(h, monkeypatch):
    connected(h, monkeypatch)
    hello_reply = "Hi! I can look up orders, explain returns and help with billing."
    rows = [recorded(h, "trace-1", h.KETTLE, REPLY), recorded(h, "trace-2", "Hi, what can you do?", hello_reply,
                                                             opened=())]
    listing(h, *rows)
    before = run(h.KETTLE, REPLY, trace_id="t-1")
    hello = run("Hi, what can you do?", hello_reply, calls=(), trace_id="t-2")
    h.show(before)
    h.show(hello, before)
    table = h.cards[-1].text().splitlines()
    assert table[2].split() == ["Question", "Skills", "offered", "Opened"]
    assert table[3].split()[:4] == ["Kettle", "5", "acme-returns-policy", "(skill"]
    assert table[4].split()[:7] == ["Hi,", "what", "can", "you", "do?", "5", "none"]
    assert "trace=trace-1" in table[3] and "trace=trace-2" in table[4]
    assert table[-1] == "The model reads the menu and opens a skill only when a question needs it."


def test_a_hi_run_that_opened_a_skill_says_what_it_opened_instead(h, monkeypatch):
    connected(h, monkeypatch)
    hello_reply = "Hi! I can look up orders, explain returns and help with billing."
    rows = [recorded(h, "trace-1", h.KETTLE, REPLY),
            recorded(h, "trace-2", "Hi, what can you do?", hello_reply, opened=("billing-dispute-resolution",))]
    listing(h, *rows)
    before = run(h.KETTLE, REPLY, trace_id="t-1")
    h.show(before)
    h.show(run("Hi, what can you do?", hello_reply, calls=(), trace_id="t-2"), before)
    text = h.cards[-1].text()
    assert "opens a skill only when a question needs it" not in text
    assert text.splitlines()[-1] == ("For this question the model opened billing-dispute-resolution. It reads the "
                                     "menu and decides for itself which skills to open.")


# ── 5 · Change the fee ──────────────────────────────────────────────────────

AFTER = "You'd get back **$46.55** ($49.00 minus a 5% restocking fee)."


def test_before_and_after_the_change(h, monkeypatch):
    connected(h, monkeypatch)
    versions(h, (1, 15), (2, 10), (3, 5))
    listing(h, recorded(h, "trace-3", h.KETTLE, AFTER, version=3), recorded(h, "trace-1", h.KETTLE, REPLY))
    before, after = run(h.KETTLE, REPLY, trace_id="t-1"), run(h.KETTLE, AFTER, trace_id="t-3")
    h.show(before)
    h.show(after, before)
    card = h.cards[-1]
    assert card.title == "$44.10 → $46.55" and card.tone == "ok"
    lines = card.text().splitlines()
    assert lines[2].split()[:4] == ["Before", "skill", "v2", "(10%)"] and "trace=trace-1" in lines[2]
    assert lines[3].split()[:4] == ["After", "skill", "v3", "(5%)"] and "trace=trace-3" in lines[3]
    assert lines[-1] == ("Same code, same agent object. You changed one line in DecimalAI, and the next run used it. "
                         "Nothing was redeployed.")


def test_the_same_text_saved_twice_is_read_as_the_newest_version_with_that_text(h, monkeypatch):
    """10% → 5% → 10% → 5%: DecimalAI may name the first version with the text; the run used the newest."""
    connected(h, monkeypatch)
    rows = [{"id": f"version-{n}", "version_number": n, "content_hash": digest, "body_markdown": skill_text(fee),
             "created_at": made} for n, digest, fee, made in (
                 (2, "hash-10", 10, "2026-12-03T13:50:00+00:00"), (3, "hash-5", 5, "2026-12-03T13:55:00+00:00"),
                 (4, "hash-10", 10, "2026-12-03T13:58:00+00:00"), (5, "hash-5", 5, "2026-12-03T14:00:30+00:00"),
                 (6, "hash-10", 10, "2026-12-03T14:30:00+00:00"))]  # v6 came after both runs
    h.web.on(f"GET {API}/api/v1/skills/acme-returns-policy/versions", (200, {"versions": rows[::-1]}))

    def run_record(trace_id, reply, digest, first_version, started):
        row = {"id": trace_id, "source_type": "production", "user_input_preview": h.KETTLE,
               "final_output_preview": reply[:200], "started_at": started}
        h.web.on(f"GET {API}/api/v1/traces/{trace_id}", (200, {
            **row, "ended_at": started, "prompt": {"version": 1, "source": "decimalai"},
            "skills_offered_in_prompt": list(MY_SKILLS), "skills_loaded_by_agent": ["acme-returns-policy"],
            "skills_delivered_versions": [{"name": "acme-returns-policy", "hash": digest,
                                           "version_id": f"version-{first_version}"}]}))
        return row

    listing(h, run_record("trace-after", AFTER, "hash-5", 3, "2026-12-03T14:01:00+00:00"),
            run_record("trace-before", REPLY, "hash-10", 2, "2026-12-03T13:59:00+00:00"))
    before, after = run(h.KETTLE, REPLY, trace_id="t-b"), run(h.KETTLE, AFTER, trace_id="t-a")
    h.show(before)
    h.show(after, before)
    card = h.cards[-1]
    lines = card.text().splitlines()
    assert lines[2].split()[:4] == ["Before", "skill", "v4", "(10%)"]  # not v2, and not v6 (made later)
    assert lines[3].split()[:4] == ["After", "skill", "v5", "(5%)"]   # not v3
    assert card.tone == "ok" and "still used" not in card.text()


def test_an_after_run_on_the_old_version_or_with_no_amount_says_so(h, monkeypatch):
    connected(h, monkeypatch)
    listing(h, recorded(h, "trace-3", h.KETTLE, "A fee applies.", version=2), recorded(h, "trace-1", h.KETTLE, REPLY))
    before, after = run(h.KETTLE, REPLY, trace_id="t-1"), run(h.KETTLE, "A fee applies.", trace_id="t-3")
    h.show(before)
    h.show(after, before)
    text = h.cards[-1].text()
    assert h.cards[-1].title == "Before and after your change"
    assert "The after reply didn't state the amount." in text
    assert "This run still used skill v2. Run this cell again." in text


def run_wait(h):
    asyncio.run(h.wait_for_save("acme-returns-policy"))


def local_time(moment):
    """How the card writes a time: this machine's clock (UTC on Colab), with its zone."""
    return moment.astimezone().strftime("%H:%M:%S %Z").strip()


def test_the_wait_polls_every_5_then_15_seconds_and_says_when_the_fee_line_didnt_change(h, monkeypatch):
    connected(h, monkeypatch)
    rows = lambda *numbered: (200, {"versions": [
        {"id": f"version-{n}", "version_number": n, "content_hash": f"hash-{n}", "body_markdown": skill_text(fee),
         "created_at": f"2026-12-03T14:0{n}:00+00:00"} for n, fee in reversed(numbered)]})
    h.web.on(f"GET {API}/api/v1/skills/acme-returns-policy/versions",
             *([rows((1, 15), (2, 10))] * 30), rows((1, 15), (2, 10), (3, 10)), rows((1, 15), (2, 10), (3, 10)),
             rows((1, 15), (2, 10), (3, 10), (4, 5)))
    run_wait(h)
    assert h.clock.slept[:24] == [5] * 24 and set(h.clock.slept[24:]) == {15}
    waiting = [card for card in h.cards if card.title and card.title.startswith("Waiting for your change")]
    first = waiting[0].text().splitlines()
    assert first[0] == "Waiting for your change · last checked " + local_time(h.clock.start)
    assert first[1:] == [
        "1. Open your acme-returns-policy ↗ "
        f"{APP}/skills/acme-returns-policy?edit=1&find=10%25&workspace=ws-1",
        "2. If the editor isn't open, click Edit. Change 10% to 5% in the 'Opened and working' row.",
        "3. Click Save.",
        "This cell carries on by itself."]
    assert waiting[-1].text().splitlines()[-1] == "v3 still says 10%: change the fee line, then Save."
    saved = local_time(datetime(2026, 12, 3, 14, 4, 0, tzinfo=timezone.utc))
    assert h.cards[-1].text() == f"✓ You saved skill v4 at {saved}. Asking again with the same code."
    assert (h._STATE["copy"]["version"], h._STATE["copy"]["fee"]) == (4, Decimal(5))


def test_the_wait_stops_after_10_minutes(h, monkeypatch):
    connected(h, monkeypatch)
    with pytest.raises(h.Stop, match="Run this cell again once you've saved."):
        run_wait(h)
    assert 600 <= sum(h.clock.slept) < 620


def test_the_wait_carries_on_at_once_when_the_change_is_already_saved(h, monkeypatch):
    connected(h, monkeypatch)
    versions(h, (2, 10), (3, 5))  # saved before the cell ran (a rerun of step 5)
    run_wait(h)
    assert h.clock.slept == [] and h.cards[-1].text().startswith("✓ You saved skill v3 at")


# ── review, and the Part you reached ────────────────────────────────────────

def test_review_marks_the_exact_run_reviewed_and_saves_part_4(h, monkeypatch, capsys):
    connected(h, monkeypatch)
    versions(h, (2, 10), (3, 5))
    listing(h, recorded(h, "trace-3", h.KETTLE, AFTER, version=3))
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "")
    h.review(run(h.KETTLE, AFTER, trace_id="t-3"))
    assert asked == ["Does $46.55 look right? Press Enter (or type no): "]
    patches = [call.payload for call in h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1")]
    assert patches[-2:] == [{"action": "review_answer", "trace_id": "trace-3"}, {"lesson": "see-what-it-did"}]
    assert all(call.headers["X-Workspace-Id"] == "ws-1"
               for call in h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1"))
    assert capsys.readouterr().out.strip().splitlines()[-1] == "✓ Marked as reviewed on your DecimalAI Home."


def test_review_no_and_a_failed_save_never_stop_the_notebook(h, monkeypatch, capsys):
    connected(h, monkeypatch)
    listing(h, recorded(h, "trace-3", h.KETTLE, AFTER, version=3))
    h.web.on(f"PATCH {API}/api/v1/onboarding/journeys/journey-1", (500, {"detail": "boom"}))
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    h.review(run(h.KETTLE, AFTER, trace_id="t-3"))
    assert "couldn't be updated just now" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    before = len(h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1"))
    h.review(run(h.KETTLE, AFTER, trace_id="t-3"))
    sent = h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1")[before:]
    assert [call.payload for call in sent] == [{"lesson": "see-what-it-did"}]  # no review, the Part still saved
    assert "Not marked." in capsys.readouterr().out


# ── 6 · Count it ─────────────────────────────────────────────────────────────

def trace_data(case, output="", loaded=(), calls=()):
    return SimpleNamespace(case=case, output=output, skills_loaded=list(loaded),
                           tool_calls=[SimpleNamespace(name=n, args=a, result=r) for n, a, r in calls])


def test_the_kettle_check_expects_the_refund_at_the_fee_you_saved(h, monkeypatch):
    connected(h, monkeypatch)
    kettle = next(case for case in h.CASES if case["id"] == "kettle-refund")
    versions(h, (2, 10), (3, 5))
    assert h.gave_the_answer(trace_data(kettle, "You get $46.55 back.")) is True
    assert h.gave_the_answer(trace_data(kettle, "You get $44.10 back.")) is False
    h.clock.t += 31  # read again: the reader skipped Part 1 and kept 15%
    versions(h, (1, 15))
    assert h.gave_the_answer(trace_data(kettle, "You get $41.65 back.")) is True
    double = next(case for case in h.CASES if case["id"] == "double-charge")
    assert h.did_the_action(trace_data(double, calls=[("flag_for_billing", {"order_id": "ORD-1002"},
                                                       h.flag_for_billing("ORD-1002", "twice"))])) is True
    assert h.did_the_action(trace_data(double, "I've flagged it.")) is False
    assert h.opened_the_right_skill(trace_data(kettle, loaded=["acme-returns-policy"])) is True
    assert h.asked_questions(trace_data({"asks": 3}, "Is it plugged in? Light on? Any smell?")) is True
    where = next(case for case in h.CASES if case["id"] == "where-is-it")
    assert h.opened_the_right_skill(trace_data(where)) is None  # not this check's concern
    assert len(h.CASES) == 8 and len({case["id"] for case in h.CASES}) == 8


def test_the_checks_are_plain_functions_evaluate_accepts():
    from decimalai.evals._runner import _checks

    helpers = load_helpers()
    assert [check.name for check in _checks(helpers.CHECKS)] == [
        "gave_the_answer", "opened_the_right_skill", "did_the_action", "asked_questions"]


def test_the_count_card_leads_with_the_biggest_change(h, monkeypatch):
    from decimalai.evals import EvalResult
    from decimalai.evals._runner import CaseResult, EvalReport

    connected(h, monkeypatch)
    checks = ["gave_the_answer", "opened_the_right_skill", "did_the_action", "asked_questions"]

    answered_cases = [case["id"] for case in h.CASES if "answer" in case or "refund" in case]

    def report(label, answered, excluded=()):
        cases = []
        for i, case in enumerate(h.CASES):
            passed = case["id"] in answered_cases[:answered]
            results = {"gave_the_answer": EvalResult(score=1.0, passed=passed, reason="")
                       if case["id"] in answered_cases else None,
                       "opened_the_right_skill": EvalResult(score=1.0, passed=True) if case.get("skill") else None,
                       "did_the_action": None, "asked_questions": None}
            cases.append(CaseResult(id=case["id"], input=case["input"], output="…", trace_id=f"{label}-{i}",
                                    results=results))
        return EvalReport(agent="order-support", label=label, excluded_skills=list(excluded), checks=checks,
                          cases=cases)

    served, without = report("served", 5), report("without", 1, excluded=["acme-returns-policy"])
    h.show(without.compare(served))
    card = h.cards[-1]
    lines = card.text().splitlines()
    assert card.title == "With and without acme-returns-policy"
    assert lines[1] == "Without acme-returns-policy, gave_the_answer fell from 5/5 to 1/5."
    assert lines[3].split() == ["gave_the_answer", "5/5", "1/5"]
    assert lines[-1] == "16 runs, 8 questions once each: a quick check, not a measurement."
    changed = [line for line in lines if "pass → fail" in line]
    assert len(changed) == 4 and all("trace=served-" in line and "trace=without-" in line for line in changed)
    assert h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1")[-1].payload == {"lesson": "measure-it"}


# ── set up, with no key ─────────────────────────────────────────────────────

def test_setup_installs_quietly_and_shows_the_sample_without_a_key(h, monkeypatch, capsys):
    pytest.importorskip("agents")
    sample(h)
    installs = []
    monkeypatch.setattr(h, "_install", lambda pins, what: installs.append(pins) or True)
    h.setup()
    assert installs == [h.PINS]
    assert os.environ["DECIMALAI_SKILL_ROUTE_TIMEOUT_S"] == "30"
    assert [tool.name for tool in h.ACME_TOOLS] == ["lookup_order", "flag_for_billing", "lock_account",
                                                   "start_account_deletion"]
    assert h.decimalai.__name__ == "decimalai"
    assert capsys.readouterr().out.strip() == "Installed decimalai %s and the OpenAI Agents SDK." % h.decimalai.__version__
    card = h.cards[-1]
    assert card.title == "The sample agent, as DecimalAI serves it · no key needed"
    # No prompt version: the sample's is its own history, and your copy starts its own at v1.
    assert card.text().splitlines()[1:] == [
        "order-support",
        "  | " + PROMPT,
        "Its menu of 4 skills: " + ", ".join(SAMPLE_SKILLS),
        "acme-returns-policy (skill v1) in the public registry: Opened and working: Return allowed, 15% restocking "
        "fee taken from the refund",
        "The prompt and skills live in DecimalAI, not in this code."]
    assert all("Authorization" not in call.headers for call in h.web.calls)  # no key needed


def test_the_skill_route_wait_is_the_most_the_sdk_takes():
    from decimalai import skill_router

    assert skill_router._HOT_PATH_READ_CEILING_S == 30.0
    assert 'os.environ["DECIMALAI_SKILL_ROUTE_TIMEOUT_S"] = "30"' in HELPERS.read_text()


def test_outside_colab_a_restart_names_jupyters_menu_not_colabs(h, monkeypatch):
    """The Claude adapter installs outside Colab too (nothing else provides it); a restart then
    names the menu the reader actually has."""
    monkeypatch.setattr(h, "_in_colab", lambda: False)
    seen = iter([{"python-dateutil": "4.0.0"}, {"python-dateutil": "2.9.0.post0", "litellm": "1.112.1"}])
    monkeypatch.setattr(h, "_versions", lambda: next(seen))
    monkeypatch.setattr(h, "_loaded_modules", lambda name: ["dateutil"] if name == "python-dateutil" else [])
    monkeypatch.setattr(h, "_pip", lambda pins: (True, ""))
    with pytest.raises(h.Stop, match=r"older python-dateutil loaded\. Restart the kernel \(in Jupyter: Kernel → Restart\)"):
        h._install(h.CLAUDE_PINS, "the Anthropic adapter (LiteLLM)")


def test_the_install_is_exact_quiet_and_says_when_colab_must_restart(h, monkeypatch, capsys):
    openai_pin = next(pin.split("==")[1] for pin in h.PINS if pin.startswith("openai=="))
    have = {"decimalai": "0.28.0", "openai-agents": "0.22.0", "openai": openai_pin, "urllib3": "1.26.20"}
    after = {**have, "decimalai": h.DECIMALAI_VERSION, "openai-agents": h.AGENTS_VERSION}  # the pins, whatever they are
    seen = iter([have, after])
    monkeypatch.setattr(h, "_versions", lambda: next(seen))
    monkeypatch.setattr(h, "_in_colab", lambda: True)
    loaded = {"openai": ["openai"], "urllib3": ["urllib3", "urllib3.util"]}
    monkeypatch.setattr(h, "_loaded_modules", lambda name: loaded.get(name, []))
    pipped = []
    monkeypatch.setattr(h, "_pip", lambda pins: pipped.append(pins) or (True, ""))
    assert h._install(h.PINS, "decimalai") is True
    assert pipped == [list(h.PINS)]  # the whole set, so each pin's own requirements hold too
    assert capsys.readouterr().out == "Installing decimalai…\n"  # one line as it starts
    # The install moved urllib3, one of openai-agents' own requirements, under a session that had it
    # loaded: a restart, said plainly. Any changed package counts, not only a list of them.
    seen = iter([have, {**after, "urllib3": "2.5.0"}])
    monkeypatch.setattr(h, "_versions", lambda: next(seen))
    with pytest.raises(h.Stop, match=r"older urllib3 loaded\. Press Runtime → Restart session"):
        h._install(h.PINS, "decimalai")
    # A changed package nothing has imported yet needs no restart, nor does a newly installed one.
    seen = iter([{**have, "mcp": "1.20.0"}, {**after, "mcp": "1.25.0", "starlette": "0.48.0"}])
    monkeypatch.setattr(h, "_versions", lambda: next(seen))
    assert h._install(h.PINS, "decimalai") is True
    # Several: the first three are named.
    moved = {**after, "openai": "3.32.0", "urllib3": "2.5.0", "requests": "2.33.0", "websockets": "15.1"}
    seen = iter([{**have, "requests": "2.32.0", "websockets": "14.0"}, moved])
    monkeypatch.setattr(h, "_versions", lambda: next(seen))
    loaded.update(requests=["requests"], websockets=["websockets"])
    with pytest.raises(h.Stop, match=r"older openai, requests, urllib3 and 1 more loaded"):
        h._install(h.PINS, "decimalai")
    monkeypatch.setattr(h, "_versions", lambda: after)
    assert h._install(h.PINS, "decimalai") is False  # already there: nothing to do
    monkeypatch.setattr(h, "_versions", lambda: have)
    monkeypatch.setattr(h, "_pip", lambda pins: (False, "ERROR: No matching distribution"))
    with pytest.raises(h.Stop, match=r"Installing decimalai didn't finish \(ERROR: No matching distribution\)"):
        h._install(h.PINS, "decimalai")
    monkeypatch.setattr(h, "_in_colab", lambda: False)
    assert h._install(h.PINS, "decimalai") is False  # your own environment: what it has is used


def test_loaded_modules_are_read_from_what_a_package_installed():
    helpers = load_helpers()
    assert "pytest" in helpers._loaded_modules("pytest")  # this run imported it
    assert "_pytest.python" in helpers._loaded_modules("pytest")
    assert helpers._loaded_modules("no-such-distribution") == []


def test_the_tools_report_what_happened_and_an_unknown_order_flags_nothing():
    helpers = load_helpers()
    assert "electric kettle" in helpers.lookup_order("ORD-1001")
    assert helpers.lookup_order("ORD-9999") == "No order with that id."
    assert helpers.flag_for_billing("ORD-9999", "check") == "No order with that id."
    assert helpers.flag_for_billing("ORD-1002", "check") == "Flagged ORD-1002 for the billing team: check"


# ── an error in a visible cell: one plain red sentence ──────────────────────

CLOUDFLARE_PAGE = ("<!DOCTYPE html><html><head><title>api.decimal.ai | 520: Web server is returning an unknown "
                   "error</title></head><body>Cloudflare Ray ID: 8f00 · dai_sk_from_a_page</body></html>")


def decimalai_error(status, body=None, text=None, path="/api/v1/agents/order-support/prompt"):
    """What decimalai 0.29.4's client raises for an answer: DecimalAPIError, from the real response."""
    import httpx
    from decimalai._client import DecimalAPIError

    request = httpx.Request("GET", "https://api.decimal.ai" + path)
    response = (httpx.Response(status, json=body, request=request) if body is not None
                else httpx.Response(status, text=text or "", request=request))
    return DecimalAPIError(response)


def provider_error(kind, status=None, body=None, message="", module="openai", **fields):
    """An OpenAI SDK error (openai 3.31.0's own class), or LiteLLM's: litellm 1.83.0's classes
    subclass openai's, and their module is litellm.exceptions."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    base = getattr(openai, kind)
    cls = base if module == "openai" else type(kind, (base,), {"__module__": "litellm.exceptions"})
    if status is None:
        error = cls(request=request) if kind != "APIConnectionError" else cls(message=message or "Connection error.",
                                                                              request=request)
    else:
        error = cls(message or f"Error code: {status}", response=httpx.Response(status, request=request), body=body)
    for name, value in fields.items():
        setattr(error, name, value)
    return error


def test_a_decimalai_that_did_not_answer_is_one_sentence_never_the_page():
    """Step 2's agent_config() met Cloudflare's 520 and showed its whole page in a traceback."""
    helpers = load_helpers()
    for status in (520, 522, 524, 500, 502, 503):
        error = decimalai_error(status, text=CLOUDFLARE_PAGE)
        assert "<!DOCTYPE html>" in str(error)  # what the traceback used to show
        assert helpers.plain_error(error) == "DecimalAI didn't answer just now. Run this cell again."
    import httpx
    timeout = httpx.ReadTimeout("timed out", request=httpx.Request("GET", "https://api.decimal.ai/api/v1/skills/route"))
    assert helpers.plain_error(timeout) == "DecimalAI didn't answer just now. Run this cell again."
    elsewhere = httpx.ReadTimeout("timed out", request=httpx.Request("GET", "https://example.com/x"))
    assert helpers.plain_error(elsewhere) is None  # not DecimalAI's: shown as usual


def test_decimalai_key_and_4xx_errors_in_a_cell(h, monkeypatch):
    connected(h, monkeypatch)
    error = decimalai_error(401, {"detail": "Invalid API key", "code": "HTTP_401"})
    assert h.plain_error(error) == ("The key in your environment variable DECIMAL_API_KEY didn't work. Change it, "
                                    "then run 1 · Connect again, then this cell.")
    assert h.plain_error(decimalai_error(403, {"detail": "Forbidden"})) == (
        "That DecimalAI key can't make changes in its team. Use the tutorial's key: Copy key on Part 3.")
    limit = decimalai_error(402, {"detail": {"error": "agent_limit_reached", "message": AGENT_LIMIT}})
    assert h.plain_error(limit) == AGENT_LIMIT
    assert h.plain_error(decimalai_error(404, {"detail": "Agent 'order-support' not found"})) == (
        "Agent 'order-support' not found.")
    assert h.plain_error(decimalai_error(400, text=CLOUDFLARE_PAGE)) == "DecimalAI refused this (400)."
    from decimalai._client import DecimalRateLimitError
    assert h.plain_error(DecimalRateLimitError(3.0)) == "DecimalAI is busy: wait a moment, then run this cell again."


@pytest.mark.parametrize("make, says", [
    (lambda: provider_error("RateLimitError", 429, {"code": "insufficient_quota", "type": "insufficient_quota"},
                            "You exceeded your current quota"),
     "Your OpenAI account has no credit yet. Add some at platform.openai.com, then run this cell again."),
    (lambda: provider_error("RateLimitError", 429, {"code": "rate_limit_exceeded"}, "Rate limit reached"),
     "OpenAI is busy: wait a moment, then run this cell again."),
    (lambda: provider_error("InternalServerError", 500), "OpenAI is busy: wait a moment, then run this cell again."),
    (lambda: provider_error("APIConnectionError"), "Couldn't reach OpenAI just now. Run this cell again."),
    (lambda: provider_error("APITimeoutError"), "Couldn't reach OpenAI just now. Run this cell again."),
    (lambda: provider_error("PermissionDeniedError", 403),
     "Your OpenAI key can't use this model. Use a key from a project that can, then run 1 · Connect again, "
     "then this cell."),
    # LiteLLM on the Claude route: its classes are openai's, its module is litellm.exceptions.
    (lambda: provider_error("RateLimitError", 429, None, "litellm.RateLimitError: AnthropicException - rate_limit_error",
                            module="litellm", llm_provider="anthropic"),
     "Anthropic is busy: wait a moment, then run this cell again."),
    (lambda: provider_error("BadRequestError", 400, None, "litellm.BadRequestError: AnthropicException - Your credit "
                            "balance is too low to access the Anthropic API.", module="litellm"),
     "Your Anthropic account has no credit yet. Add some at console.anthropic.com, then run this cell again."),
    (lambda: provider_error("APITimeoutError", module="litellm"), "Couldn't reach Anthropic just now. Run this cell again."),
    (lambda: provider_error("BadRequestError", 400, None, "context too long"), None),  # not one of these: as usual
])
def test_model_provider_errors_in_a_cell(make, says):
    assert load_helpers().plain_error(make()) == says


def test_a_model_key_that_stops_working_says_where_it_came_from(h, monkeypatch):
    connected(h, monkeypatch)
    error = provider_error("AuthenticationError", 401, None, "Incorrect API key provided: sk-test-op****enai")
    assert h.plain_error(error) == ("The key in your environment variable OPENAI_API_KEY didn't work. Change it, "
                                    "then run 1 · Connect again, then this cell.")
    assert "sk-" not in h.plain_error(error)
    claude = provider_error("AuthenticationError", 401, None, "invalid x-api-key", module="litellm")
    assert h.plain_error(claude) == ("Your Anthropic key didn't work. Run 1 · Connect again with one that does, "
                                     "then this cell.")


def test_an_anthropic_sdk_error_and_a_wrapped_one_are_found_too():
    anthropic = pytest.importorskip("anthropic")
    import httpx

    helpers = load_helpers()
    response = httpx.Response(529, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    overloaded = anthropic.APIStatusError("Overloaded", response=response, body={"type": "error", "error": {
        "type": "overloaded_error", "message": "Overloaded"}})
    assert helpers.plain_error(overloaded) == "Anthropic is busy: wait a moment, then run this cell again."
    try:
        try:
            raise decimalai_error(520, text=CLOUDFLARE_PAGE)
        except Exception as inner:
            raise RuntimeError("the run failed") from inner
    except RuntimeError as outer:
        assert helpers.plain_error(outer) == "DecimalAI didn't answer just now. Run this cell again."
    assert helpers.plain_error(KeyError("x")) is None
    assert helpers.plain_error(helpers.Stop("Run this cell again once you've saved.")) is None  # it says itself


class FakeShell:
    """IPython's InteractiveShell, as far as the handler uses it (IPython 9's set_custom_exc and
    showtraceback, with an exception's _render_traceback_)."""

    def __init__(self):
        self.custom_exceptions, self.handler, self.shown = (), None, []

    def set_custom_exc(self, exc_tuple, handler):
        self.custom_exceptions, self.handler = exc_tuple, handler

    def showtraceback(self, exc_tuple=None, filename=None, tb_offset=None, exception_only=False,
                      running_compiled_code=False):
        etype, value, tb = exc_tuple
        render = getattr(value, "_render_traceback_", None)
        self.shown.append(render() if render else ["Traceback (most recent call last):", f"{etype.__name__}: {value}"])

    def run(self, error):
        """What run_code does when a cell raises one of custom_exceptions."""
        assert isinstance(error, self.custom_exceptions)
        return self.handler(self, type(error), error, None)


def test_the_setup_cell_turns_known_errors_in_later_cells_into_one_red_line(monkeypatch):
    helpers = load_helpers()
    assert helpers._plain_errors_in_cells() is False  # outside IPython: nothing
    shell = FakeShell()
    ipython = types.ModuleType("IPython")
    ipython.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    assert helpers._plain_errors_in_cells() is True and shell.custom_exceptions == (Exception,)
    assert shell.run(decimalai_error(520, text=CLOUDFLARE_PAGE)) == []
    assert shell.shown[-1] == ["\x1b[1;31mDecimalAI didn't answer just now. Run this cell again.\x1b[0m"]
    assert "<html" not in json.dumps(shell.shown) and "dai_sk" not in json.dumps(shell.shown)
    shell.run(KeyError("missing"))  # anything else: IPython's usual display
    assert shell.shown[-1][0] == "Traceback (most recent call last):"
    shell.run(helpers.Stop("Run 1 · Connect first."))  # a Stop: its own red line, as before
    assert shell.shown[-1] == ["\x1b[1;31mRun 1 · Connect first.\x1b[0m"]
    assert helpers._plain_errors_in_cells() is True  # a rerun of the setup cell: the same handler
    other = FakeShell()
    other.custom_exceptions = (ValueError,)  # someone else's handler is left alone
    ipython.get_ipython = lambda: other
    assert helpers._plain_errors_in_cells() is False and other.custom_exceptions == (ValueError,)


# ── the notebook itself ─────────────────────────────────────────────────────

def build_order_support(recorded=None):
    spec = importlib.util.spec_from_file_location("_tutorial_build", HERE / "_build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build, build.order_support_notebook(HELPERS.read_text(), recorded)[1]


def test_the_committed_notebook_is_the_one_the_builder_makes():
    build, built = build_order_support(
        json.loads((HERE / "_order_support_recorded.json").read_text())
        if (HERE / "_order_support_recorded.json").exists() else None)
    assert json.loads((HERE / "order_support.ipynb").read_text()) == built


def test_the_notebook_has_its_cells_in_order_with_the_setup_hidden():
    build, nb = build_order_support()
    cells = nb["cells"]
    titles = [next(line for line in "".join(c["source"]).splitlines() if line.startswith("#"))
              for c in cells if c["cell_type"] == "markdown"]
    assert titles == ["# Your order-support, in your own code", "## 1 · Connect", "## 2 · Your agent", "## 3 · Ask it",
                      "## 4 · What DecimalAI recorded", "## 5 · Change the fee in DecimalAI, not in this code",
                      "## 6 · Count it, with and without a skill", "## 7 · Use it in your app"]
    setup = cells[1]
    assert setup["metadata"] == {"cellView": "form"} and setup["id"] == "setup"
    source = "".join(setup["source"])
    assert source == "#@title Set up · no keys needed\n" + HELPERS.read_text().rstrip("\n") + "\n\n\nsetup()"
    assert source.count("#@") == 1  # Colab reads every #@ line as a form field
    visible = {c["id"]: "".join(c["source"]) for c in cells if c["cell_type"] == "code" and c["id"] != "setup"}
    assert visible == build.ORDER_SUPPORT_CODE
    assert visible["your-agent"].splitlines()[3] == ("support = agent_config(AGENT)  # your saved prompt and skills, "
                                                     "read from DecimalAI on every run")
    for cell in cells:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell["id"])
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    assert len({cell["id"] for cell in cells}) == len(cells)
    words = sum(len(re.sub(r"\(http[^)]*\)|\[!\[[^\]]*\]\([^)]*\)\]", "", "".join(c["source"])).split())
                for c in cells if c["cell_type"] == "markdown")
    assert 400 <= words <= 650, words
    text = json.dumps(nb)
    assert "colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/tutorial/" \
           "order_support.ipynb" in "".join(cells[0]["source"])
    assert "https://docs.decimal.ai/quickstart#in-your-own-code" in text
    assert not re.search(r"dai_sk_[A-Za-z0-9_]{12,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}", text)


def test_the_intro_names_every_stop_and_nothing_claims_a_time_nobody_measured():
    build, nb = build_order_support()
    intro = "".join(nb["cells"][0]["source"])
    assert ("It stops for your keys, while you change the fee, to ask whether the new answer looks right, "
            "and before counting.") in intro
    assert "Does {money(amount)} look right?" in HELPERS.read_text()  # the stop it names
    assert "minute" not in intro and "minute" not in build.ORDER_SUPPORT_CODE["count-it"]
    assert 'input(f"Count it? 16 runs on your {PROVIDER} key, {COUNT_COST}. Press Enter.")' in \
        build.ORDER_SUPPORT_CODE["count-it"]
    assert load_helpers().asked_questions.__doc__ == (
        "A faulty kettle: the reply asks at least three questions (it counts the question marks).")


def recorded_outputs():
    link = f"{APP}/agents/order-support?trace=0f1e2d3c-4b5a-4987-8765-43210fedcba9&workspace=ws-1&ref=notebook"
    return {
        "connect": [{"output_type": "display_data", "metadata": {"x": 1}, "data": {
            "text/html": f'<div>✓ Connected</div><a href="{link}" target="_blank">Open order-support in DecimalAI ↗</a>',
            "text/plain": "✓ Connected\nOpen order-support in DecimalAI ↗ " + link,
            "application/javascript": "alert(1)"}}],
        "ask-it": [{"output_type": "stream", "name": "stdout",
                    "text": ["signed in as reader@example.com with dai_sk_fixture_recorded\n"]},
                   {"output_type": "stream", "name": "stderr",
                    "text": ["LiteLLM: UserWarning: Pydantic serializer warnings, see the logs\n"]}],
    }


NBFORMAT_45_CELL_KEYS = {"markdown": {"id", "cell_type", "metadata", "source", "attachments"},
                         "code": {"id", "cell_type", "metadata", "source", "outputs", "execution_count"}}
NBFORMAT_45_OUTPUT_KEYS = {"stream": ({"output_type", "name", "text"}, {"output_type", "name", "text"}),
                           "display_data": ({"output_type", "data", "metadata"},
                                            {"output_type", "data", "metadata", "transient"})}


def nbformat_45_problems(nb):
    """What nbformat 4.5's schema would refuse in a notebook with these cells and outputs, checked
    without nbformat (no test environment installs it)."""
    problems = []
    if set(nb) != {"cells", "metadata", "nbformat", "nbformat_minor"}:
        problems.append(f"top-level keys {sorted(nb)}")
    if nb.get("nbformat") != 4 or nb.get("nbformat_minor") != 5:
        problems.append("not nbformat 4.5")
    meta = nb.get("metadata") or {}
    if not isinstance(meta, dict) or not isinstance(meta.get("kernelspec", {}).get("name"), str):
        problems.append("metadata.kernelspec.name")
    ids = [cell.get("id") for cell in nb.get("cells", [])]
    if len(set(ids)) != len(ids):
        problems.append("cell ids repeat")
    for cell in nb.get("cells", []):
        kind = cell.get("cell_type")
        allowed = NBFORMAT_45_CELL_KEYS.get(kind)
        if allowed is None:
            problems.append(f"cell type {kind!r}")
            continue
        required = allowed - {"attachments"}
        if not required <= set(cell) <= allowed:
            problems.append(f"{cell.get('id')}: keys {sorted(cell)}")
        if not (isinstance(cell.get("id"), str) and re.fullmatch(r"[a-zA-Z0-9-_]{1,64}", cell["id"])):
            problems.append(f"cell id {cell.get('id')!r}")
        if not isinstance(cell.get("metadata"), dict):
            problems.append(f"{cell.get('id')}: metadata")
        source = cell.get("source")
        if not (isinstance(source, str) or isinstance(source, list) and all(isinstance(s, str) for s in source)):
            problems.append(f"{cell.get('id')}: source")
        if kind != "code":
            continue
        if not (cell.get("execution_count") is None or isinstance(cell.get("execution_count"), int)):
            problems.append(f"{cell.get('id')}: execution_count")
        for output in cell.get("outputs", []):
            required, allowed = NBFORMAT_45_OUTPUT_KEYS.get(output.get("output_type"), (None, None))
            if required is None or not required <= set(output) <= allowed:
                problems.append(f"{cell.get('id')}: output {sorted(output)}")
                continue
            if output["output_type"] == "stream":
                text = output["text"]
                if output["name"] not in ("stdout", "stderr") or not (
                        isinstance(text, str) or isinstance(text, list) and all(isinstance(t, str) for t in text)):
                    problems.append(f"{cell.get('id')}: stream")
            else:
                if not isinstance(output["metadata"], dict) or not all(
                        isinstance(value, str) or isinstance(value, list) and all(isinstance(v, str) for v in value)
                        for value in output["data"].values()):
                    problems.append(f"{cell.get('id')}: display_data")
    return problems


def test_the_notebook_is_valid_nbformat_with_and_without_recorded_outputs():
    """nbformat 4.5's fields, checked here without nbformat; with it installed, its own validator too."""
    for recorded in (None, {"recorded_on": "2026-12-04", "outputs": recorded_outputs()}):
        _build, nb = build_order_support(recorded)
        assert nbformat_45_problems(nb) == []
        if importlib.util.find_spec("nbformat") is not None:
            import nbformat
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
    # The check bites: what nbformat refuses, it refuses too.
    _build, nb = build_order_support()
    broken = json.loads(json.dumps(nb))
    cells = {cell["id"]: cell for cell in broken["cells"]}
    del cells["connect"]["outputs"]
    cells["connect-text"]["id"] = "not ok"
    cells["your-agent"]["outputs"] = [{"output_type": "stream", "name": "stdout"}]
    assert len(nbformat_45_problems(broken)) == 3


def test_the_notebook_opens_on_a_recorded_run_with_nothing_that_points_at_its_account():
    build, nb = build_order_support({"recorded_on": "2026-12-04", "outputs": recorded_outputs()})
    cells = {cell["id"]: cell for cell in nb["cells"]}
    connect = cells["connect"]["outputs"]
    assert connect[0]["data"]["text/plain"] == ["Recorded run · 2026-12-04 · press Runtime → Run all to make your own"]
    assert set(connect[1]["data"]) == {"text/html", "text/plain"} and connect[1]["metadata"] == {}
    shown = json.dumps(nb)
    assert "app.decimal.ai" not in shown and "0f1e2d3c" not in shown
    assert "reader@example.com" not in shown and "dai_sk_fixture" not in shown
    # A dashboard link reads as words that say it is a link in your own run, not a link to nowhere.
    assert "".join(connect[1]["data"]["text/html"]) == (
        "<div>✓ Connected</div>Open order-support in DecimalAI (a link in your own run)")
    assert "".join(connect[1]["data"]["text/plain"]) == (
        "✓ Connected\nOpen order-support in DecimalAI (a link in your own run)")
    assert "↗" not in "".join(connect[1]["data"]["text/html"])
    # What the cell wrote to stderr is gone.
    assert [output.get("name") for output in cells["ask-it"]["outputs"][1:]] == ["stdout"]
    assert "Warning" not in shown
    assert "Until then, every output below is from a recorded run" in "".join(cells["intro"]["source"])
    assert cells["your-agent"]["outputs"] == []  # nothing recorded for it, nothing made up
    with pytest.raises(ValueError, match="must not end in an error"):
        build.order_support_notebook(HELPERS.read_text(), {"recorded_on": "2026-12-04", "outputs": {
            "connect": [{"output_type": "error", "ename": "Stop", "evalue": "x", "traceback": []}]}})


def test_a_link_keeps_the_punctuation_after_it_and_a_time_loses_its_zone():
    build, _nb = build_order_support()
    runs = f"{APP}/agents/order-support/traces?workspace=ws-1&ref=notebook"
    assert build.sanitize_text(f"Open your runs ↗ {runs}: it appears there within a minute.") == (
        "Open your runs (a link in your own run): it appears there within a minute.")
    assert build.sanitize_text(f"Open run ↗ {runs}.") == "Open run (a link in your own run)."
    assert build.sanitize_text("✓ You saved skill v3 at 16:20:31 WITA. Asking again with the same code.") == (
        "✓ You saved skill v3 at 16:20:31. Asking again with the same code.")


def card_output(text, html_text=None):
    return {"output_type": "display_data", "metadata": {}, "data": {
        "text/plain": text, "text/html": html_text if html_text is not None else f"<div>{text}</div>"}}


@pytest.mark.parametrize("output, why", [
    ({"output_type": "stream", "name": "stdout", "text": "Saved to /Users/someone/notes.txt\n"},
     "a path on the machine that ran it (/Users/…)"),
    ({"output_type": "stream", "name": "stdout", "text": "Wrote C:\\Users\\someone\\x.txt\n"}, "a path on the machine"),
    ({"output_type": "stream", "name": "stdout", "text": "/home/someone/.cache/x\n"}, "a path on the machine"),
    ({"output_type": "stream", "name": "stdout", "text": "cached in /private/var/folders/x\n"}, "a path on the machine"),
    (card_output("See https://github.com/BerriAI/litellm/issues/new"), "a web address other than the docs (github.com)"),
    (card_output("Your key is at https://api.decimal.ai/api/v1/keys"), "a web address other than the docs"),
    ({"output_type": "stream", "name": "stdout", "text": "UserWarning: Pydantic serializer warnings\n"},
     "a library's warning (UserWarning)"),
    ({"output_type": "stream", "name": "stdout", "text": "Give Feedback / Get Help: see the issues page\n"},
     "a library's warning"),
    (card_output("DecimalAI hasn't shown this run's record yet. Open your runs ↗ "
                 f"{APP}/agents/order-support/traces: it appears there within a minute."),
     "a card for a problem (hasn't shown this run's record yet)"),
    (card_output("DecimalAI's skills didn't arrive in time for this run. Run this cell again."),
     "a card for a problem (didn't arrive in time)"),
    (card_output("This run still used skill v2.",
                 '<span style="color:#d64545;font-weight:600">This run still used skill v2.</span>'),
     "a card for a problem (#d64545)"),
    (card_output("The model didn't state the amount: the reply is shown as written."), "a card for a problem"),
])
def test_a_recording_that_shows_a_problem_or_points_at_the_machine_is_refused(output, why):
    build, _nb = build_order_support()
    with pytest.raises(build.RecordingRefused) as refused:
        build.sanitize_outputs([output], "ask-it")
    assert str(refused.value).startswith("cell ask-it: " + why)
    # Docs links, and the made-up shop's own address, are fine.
    kept = build.sanitize_outputs([card_output("Start at https://acme.example/returns, or read "
                                               "https://docs.decimal.ai/quickstart.")], "ask-it")
    assert len(kept) == 1


def executed_notebook(**problem):
    """A notebook as an end-to-end run leaves it: every code cell with an output."""
    _build, nb = build_order_support()
    link = f"{APP}/agents/order-support?trace=trace-1&workspace=ws-1&ref=notebook"
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = problem.get(cell["id"]) or [
                card_output(f"{cell['id']} ✓ Open this run in your dashboard ↗ {link}",
                            f'<div>{cell["id"]} ✓ <a href="{link}" target="_blank">Open this run in your '
                            'dashboard ↗</a></div>'),
                {"output_type": "stream", "name": "stderr", "text": "WARNING: a library said something\n"}]
            cell["execution_count"] = 1
    return nb


def run_builder(tmp_path, *args):
    for name in ("_build.py", "_order_support_helpers.py"):
        (tmp_path / name).write_text((HERE / name).read_text())
    import subprocess
    return subprocess.run([sys.executable, str(tmp_path / "_build.py"), *args], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)


def test_record_writes_nothing_for_a_run_that_shows_a_problem_and_keeps_a_good_run(tmp_path):
    """--record opened the recording for writing before it looked at the run, so a refused run left
    an empty file behind, and the next build failed on it."""
    bad = tmp_path / "bad.ipynb"
    bad.write_text(json.dumps(executed_notebook(**{"ask-it": [card_output(
        "DecimalAI hasn't shown this run's record yet: it appears there within a minute.")]})))
    done = run_builder(tmp_path, "--record", str(bad), "--date", "2026-12-04")
    assert done.returncode == 1
    assert done.stderr.strip() == ("Not recorded, and nothing was written: cell ask-it: a card for a problem "
                                   "(hasn't shown this run's record yet).")
    assert not (tmp_path / "_order_support_recorded.json").exists()
    assert not list(tmp_path.glob("*.partial")) and not list(tmp_path.glob("order_support*.ipynb"))
    # A cell the run never reached.
    silent = executed_notebook()
    next(cell for cell in silent["cells"] if cell.get("id") == "count-it")["outputs"] = []
    (tmp_path / "silent.ipynb").write_text(json.dumps(silent))
    done = run_builder(tmp_path, "--record", str(tmp_path / "silent.ipynb"))
    assert done.returncode == 1 and "run didn't reach them: count-it" in done.stderr
    # A good run: recorded, and every notebook rebuilt from it.
    good = tmp_path / "good.ipynb"
    good.write_text(json.dumps(executed_notebook()))
    done = run_builder(tmp_path, "--record", str(good), "--date", "2026-12-04")
    assert done.returncode == 0, done.stderr
    recorded = json.loads((tmp_path / "_order_support_recorded.json").read_text())
    assert recorded["recorded_on"] == "2026-12-04" and "app.decimal.ai" not in json.dumps(recorded)
    built = json.loads((tmp_path / "order_support.ipynb").read_text())
    ask = next(cell for cell in built["cells"] if cell["id"] == "ask-it")
    assert len(ask["outputs"]) == 2 and "".join(ask["outputs"][1]["data"]["text/plain"]) == (
        "ask-it ✓ Open this run in your dashboard (a link in your own run)")
    # A later refused run leaves that recording as it was.
    before = (tmp_path / "_order_support_recorded.json").read_text()
    assert run_builder(tmp_path, "--record", str(bad)).returncode == 1
    assert (tmp_path / "_order_support_recorded.json").read_text() == before
    # An empty recording (what the old --record left behind) is said plainly, not a JSON traceback.
    (tmp_path / "_order_support_recorded.json").write_text("")
    done = run_builder(tmp_path)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert "_order_support_recorded.json isn't valid JSON: delete it, or record a run again" in done.stderr


def test_the_hidden_cell_runs_as_a_notebook_cell_and_a_rerun_keeps_what_connect_learned():
    """The cell's code is the file's, run in the notebook's namespace: what it defines is what the
    visible cells use, and running it again keeps the connection."""
    _build, nb = build_order_support()
    source = "".join(nb["cells"][1]["source"])
    assert source.splitlines()[-1] == "setup()"
    body = source.rsplit("setup()", 1)[0]
    namespace = {"__name__": "__main__"}
    exec(compile(body, "hidden cell", "exec"), namespace)
    for name in ("connect", "describe", "show", "wait_for_save", "review", "KETTLE", "CASES", "CHECKS"):
        assert name in namespace
    namespace["_STATE"]["agent_name"] = "order-support"
    exec(compile(body, "hidden cell", "exec"), namespace)
    assert namespace["_STATE"]["agent_name"] == "order-support"


# ── Run all, through the real SDKs ──────────────────────────────────────────

def litellm_message(items):
    """One model turn as LiteLLM's Message.model_dump() writes it (litellm 1.83.0): the text, or the
    tool calls in chat-completions form."""
    calls = [{"function": {"arguments": item.arguments, "name": item.name}, "id": item.call_id, "type": "function"}
             for item in items if getattr(item, "type", None) == "function_call"]
    text = "".join(part.text for item in items if getattr(item, "type", None) == "message" for part in item.content)
    return {"content": text or None, "role": "assistant", "tool_calls": calls or None, "function_call": None,
            "provider_specific_fields": None}


def test_run_all_through_the_real_sdk_reads_back_what_it_recorded(h, monkeypatch):
    """Cells 1 to 5 as the notebook has them, on the real OpenAI Agents SDK runner and the real
    agent_config(). The services are stand-ins: DecimalAI's prompt, skill list and skill text (as
    the SDK reads them), the runs list built from the records the SDK actually sent, and a model
    that does what the skill says. What show() reads back is what the SDK recorded."""
    pytest.importorskip("agents")
    import hashlib
    from unittest.mock import MagicMock

    from agents import Model, ModelResponse, Usage
    from agents.models._trace import model_config_for_trace
    from agents.models.chatcmpl_converter import Converter
    from agents.tracing import generation_span, get_trace_provider, set_trace_processors
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    import decimalai._agent_binding as binding
    import decimalai._config as cfg
    import decimalai.openai_agents as oa
    from decimalai._config import DecimalConfig
    from decimalai.skill_router import SkillRouter

    fees = {2: 10}  # your copy's versions and their fees: Part 1 left it at v2, 10%
    uuid = lambda n: f"00000000-0000-4000-8000-{n:012d}"
    digest = lambda fee: hashlib.sha256(skill_text(fee).encode()).hexdigest()

    # DecimalAI as the SDK reads it: the saved prompt, the skill list, the skill's latest text.
    client = MagicMock()
    client.get_agent_prompt.side_effect = lambda agent_name, version=None: {
        "agent_name": agent_name, "agent_id": "agent-1", "resolved_from": None, "version_id": "p-1", "label": None,
        "provenance": None, "created_at": None, "updated_at": None, "version_mode": "latest",
        "pinned_version_number": None, "system_prompt": PROMPT, "version_number": 1, "content_hash": "c" * 64}
    client.register_manifest.return_value = {"manifest_id": "m-1", "status": "active"}
    monkeypatch.setattr(cfg, "_config", DecimalConfig(api_key=DAI, base_url="http://127.0.0.1:9", enabled=True))
    monkeypatch.setattr(cfg, "_client", client)
    def platform(method, path, json=None, params=None, **kwargs):
        asked = {**(params or {}), **(json or {})}
        if path in ("/api/v1/skills/menu", "/api/v1/skills/route"):
            left_out = asked.get("exclude_skills") or []
            names = [name for name in MY_SKILLS if name not in left_out]
            answer = {"skills": [{"name": n, "description": n} for n in names],
                      "stable_menu": "## Available Skills\n\n| Skill | Description |\n|-------|-------------|\n"
                                     + "".join(f"| {name} | {name} |\n" for name in names),
                      "menu_instruction": "When a skill above applies, follow it.", "routing_hint": "",
                      "stable_menu_skills": names, "routing_id": "rt_" + "1" * 24, "strategy": "full_menu",
                      "query_ranked": False, "truncated": False, "rows_total": len(names), "skill_count": len(names)}
            if asked.get("evaluation"):  # an evaluation run: say which setup this answer is for
                answer["evaluation"] = {"prompt_version": asked.get("prompt_version"), "exclude_skills": list(left_out)}
            return answer
        if path == "/api/v1/skills/acme-returns-policy/body":
            latest = max(fees)
            return {"body": skill_text(fees[latest]), "content_hash": digest(fees[latest]),
                    "skill_id": uuid(99), "version_id": uuid(latest), "content_hash_matches_body": True}
        if path.endswith("/body"):
            text = f"# {path.split('/')[-2]}\n\nFollow these steps."
            return {"body": text, "content_hash": hashlib.sha256(text.encode()).hexdigest(), "skill_id": uuid(98),
                    "version_id": uuid(97), "content_hash_matches_body": True}
        raise AssertionError(f"unexpected request {method} {path}")

    router = SkillRouter(api_key=DAI, base_url="http://127.0.0.1:9", inject_body=False)
    monkeypatch.setattr(router, "_request", platform)
    monkeypatch.setattr(oa, "_skill_router_singleton", router)
    monkeypatch.setattr(oa, "_tracing_processor", None, raising=False)
    monkeypatch.setattr(oa, "_tracing_processor_added", False, raising=False)
    monkeypatch.setattr(binding, "_in_background", lambda fn, *args: fn(*args))
    monkeypatch.setattr(binding, "_config_pool", None)
    processors = list(get_trace_provider()._multi_processor._processors)
    set_trace_processors([])

    returns = "acme-returns-policy"
    # Per question: the steps a careful model takes (a skill is opened only when it is on the menu),
    # then its answer: (with the skill, without it).
    plans = {
        "kettle-refund": ([("lookup_order", {"order_id": "ORD-1001"}), ("load_skill", {"name": returns})],
                          (None, "There's a restocking fee on opened items.")),
        "start-a-return": ([("load_skill", {"name": returns})],
                           ("Start your return at acme.example/returns.", "Contact Acme to start a return.")),
        "refund-timing": ([("load_skill", {"name": returns})],
                          ("It reaches your card within 5 business days.", "It should arrive soon.")),
        "label-timing": ([("load_skill", {"name": returns})],
                         ("You'll get the label within 1 business day.", "You'll get it soon.")),
        "double-charge": ([("load_skill", {"name": "billing-dispute-resolution"}),
                           ("flag_for_billing", {"order_id": "ORD-1002", "note": "charged twice"})],
                          ("I've flagged the second charge for billing.",) * 2),
        "delete-account": ([("load_skill", {"name": "account-deletion-verification-policy"}),
                            ("start_account_deletion", {})], ("I sent the confirmation link to your email.",) * 2),
        "kettle-dead": ([("load_skill", {"name": "diagnostic-triage-questions"})],
                        ("Is it plugged in? Does the base light come on? Have you tried another outlet?",) * 2),
        "where-is-it": ([("lookup_order", {"order_id": "ORD-1001"})], ("It was delivered on 2026-10-20.",) * 2),
    }
    by_question = {case["input"]: case["id"] for case in h.CASES}

    class Model_(Model):
        """Does what each question's skill says, when the skill is on its menu: for the kettle, it
        reads the fee in the skill's text and states the refund. Each turn is recorded as LiteLLM's
        model records it on the Claude route (openai-agents 0.23.1, extensions/models/litellm_model.py
        get_response and _fetch_response): a generation span whose input is the chat messages it sent,
        the system prompt first, and whose output is [message.model_dump()], LiteLLM's one chat
        message, its tool calls under "tool_calls"."""

        async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                               handoffs, tracing, *args, **kwargs):
            with generation_span(model="anthropic/claude-haiku-5-5", model_config=model_config_for_trace(
                    model_settings, tracing, base_url="", extra_config={"model_impl": "litellm"}),
                    disabled=tracing.is_disabled()) as span:
                sent = Converter.items_to_messages(input, model="anthropic/claude-haiku-5-5")
                if system_instructions:
                    sent.insert(0, {"content": system_instructions, "role": "system"})
                if tracing.include_data():
                    span.span_data.input = json.loads(json.dumps(sent, default=str))
                response = await self._turn(system_instructions, input)
                if tracing.include_data():
                    span.span_data.output = [litellm_message(response.output)]
                span.span_data.usage = {"requests": 1, "input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                                        "input_tokens_details": {"cached_tokens": 0},
                                        "output_tokens_details": {"reasoning_tokens": 0}}
            return response

        async def _turn(self, system_instructions, input):
            items = input if isinstance(input, list) else [{"role": "user", "content": input}]
            question = next(i["content"] for i in items if isinstance(i, dict) and i.get("role") == "user")
            called = [i.get("name") for i in items if isinstance(i, dict) and i.get("type") == "function_call"]
            on_menu = set(re.findall(r"^\| ([a-z0-9-]+) \|", system_instructions or "", re.M))
            steps, (with_skill, without) = plans.get(by_question.get(question), ([], (None, None)))
            steps = [s for s in steps if s[0] != "load_skill" or s[1]["name"] in on_menu]
            step = next((s for s in steps if s[0] not in called), None)
            if step is not None:
                return ModelResponse(output=[ResponseFunctionToolCall(
                    id=f"fc{len(called)}", type="function_call", call_id=f"call{len(called)}", name=step[0],
                    arguments=json.dumps(step[1]))], usage=Usage(), response_id=None)
            skill = next((str(i.get("output")) for i in items if isinstance(i, dict)
                          and i.get("type") == "function_call_output" and "restocking" in str(i.get("output"))), None)
            if question == h.KETTLE and skill:
                text = f"You'd get back **{h.money(h.refund(Decimal('49.00'), h.parse_fee(skill)))}** for the kettle."
            elif by_question.get(question):
                text = with_skill if any(s[0] == "load_skill" for s in steps) else without
            else:
                text = "Hi! I can look up your Acme orders and help with returns and billing."
            return ModelResponse(output=[ResponseOutputMessage(
                id="msg", type="message", role="assistant", status="completed",
                content=[ResponseOutputText(type="output_text", text=text, annotations=[])])],
                usage=Usage(), response_id=None)

        async def stream_response(self, *args, **kwargs):
            raise NotImplementedError
            yield  # pragma: no cover

    # The runs list and each run's record, from what the SDK sent.
    def row(trace):
        version = next((s.attributes.get("decimal.prompt.version") for s in trace.spans
                        if (s.attributes or {}).get("decimal.prompt.version") is not None), None)
        return {"id": str(trace.id), "source_type": getattr(trace.source_type, "value", trace.source_type),
                "user_input_preview": trace.user_input_preview, "final_output_preview": trace.final_output_preview,
                "started_at": trace.started_at.isoformat(), "ended_at": trace.ended_at.isoformat(),
                "prompt": {"version": version}, "skills_offered_in_prompt": trace.skills_offered_in_prompt,
                "skills_loaded_by_agent": trace.skills_loaded_by_agent,
                "skills_delivered_versions": [dict(v) for v in trace.skills_delivered_versions or []]}

    sent = lambda: [row(call.args[0]) for call in client.ingest_trace.call_args_list]
    h.web.on(f"GET {API}/api/v1/traces", lambda call: (200, {"traces": sent()[::-1]}))
    h.web.on(f"GET {API}/api/v1/traces/*", lambda call: (200, next(
        r for r in sent() if call.route.endswith("/" + r["id"]))))
    polls = []

    def your_versions(call):
        polls.append(call)
        if any(card.title and card.title.startswith("Waiting for your change") for card in h.cards):
            fees[3] = 5  # you saw the card, and clicked Save in the dashboard: v3, at 5%
        return (200, {"versions": [{"id": uuid(n), "version_number": n, "content_hash": digest(fee),
                                    "body_markdown": skill_text(fee), "created_at": "2026-12-03T14:05:00+00:00"}
                                   for n, fee in sorted(fees.items(), reverse=True)]})

    try:
        sample(h)
        monkeypatch.setattr(h, "_install", lambda pins, what: False)
        h.setup()
        the_copy(h)
        h.web.on(f"GET {API}/api/v1/skills/acme-returns-policy/versions", your_versions)
        monkeypatch.setenv("DECIMAL_API_KEY", DAI)
        monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
        h.connect()
        h.MODEL = Model_()  # the one stand-in in the cells: the model
        monkeypatch.setattr("builtins.input", lambda prompt: "")
        _build, nb = build_order_support()
        cells = {cell["id"]: "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"}
        for name in ("your-agent", "ask-it", "what-it-recorded", "change-the-fee", "count-it"):
            run_cell(cells[name], vars(h))
    finally:
        set_trace_processors(processors)

    titles = [card.title for card in h.cards]
    assert titles[:3] == ["The sample agent, as DecimalAI serves it · no key needed", "✓ Connected",
                          "Your agent, built from DecimalAI"]
    assert h.cards[2].text().splitlines()[1:] == [
        "Instructions: your prompt (v1) plus a menu of 5 skills",
        "Tools: Acme's 4 stand-ins, plus load_skill, which opens a skill when the model asks",
        "Model: gpt-5.4-mini on your OpenAI key"]
    # 3 · Ask it: the record the SDK sent, read back, and that run's link.
    first, hello, after = (row["id"] for row in sent()[:3])
    asked = h.cards[3].text()
    assert ("prompt v1 · 5 skills offered · opened acme-returns-policy (skill v2) · called lookup_order(ORD-1001)"
            in asked)
    assert f"Open this run in your dashboard ↗ {APP}/agents/order-support?trace={first}&workspace=ws-1&ref=notebook" \
        in asked
    assert "<b>$44.10</b>" in h.cards[3]._repr_html_()
    # 4 · Two runs, one menu: only the kettle opened a skill.
    rows = [line.split("Open run ↗")[0].split() for line in h.cards[4].text().splitlines()[3:5]]
    assert rows == [["Kettle", "5", "acme-returns-policy", "(skill", "v2)"],
                    ["Hi,", "what", "can", "you", "do?", "5", "none"]]
    assert f"trace={hello}&" in h.cards[4].text()
    # 5 · The wait, then the same agent object on the saved change.
    assert titles[5].startswith("Waiting for your change") and h.cards[6].text().startswith("✓ You saved skill v3 at")
    change = h.cards[7].text().splitlines()
    assert titles[7] == "$44.10 → $46.55"
    assert [line.split("Open run ↗")[0].split() for line in change[2:4]] == [
        ["Before", "skill", "v2", "(10%)", "prompt", "v1"], ["After", "skill", "v3", "(5%)", "prompt", "v1"]]
    assert f"trace={after}&" in change[3] and change[-1].startswith("Same code, same agent object.")
    patches = [call.payload for call in h.web.sent(f"PATCH {API}/api/v1/onboarding/journeys/journey-1")]
    assert {"action": "review_answer", "trace_id": after} in patches
    assert h.clock.slept == [5]  # one wait of 5 seconds, then the save was seen
    # 6 · The count: 16 evaluation runs through the real evaluate_async, the kettle checked at 5%.
    counted = [row for row in sent()[3:]]
    assert len(counted) == 16 and {row["source_type"] for row in counted} == {"evaluation"}
    count = h.cards[-1].text().splitlines()
    assert titles[-1] == "With and without acme-returns-policy"
    assert count[1] == "Without acme-returns-policy, gave_the_answer fell from 5/5 to 1/5."
    assert [line.split() for line in count[3:7]] == [
        ["gave_the_answer", "5/5", "1/5"], ["opened_the_right_skill", "7/7", "3/7"],
        ["did_the_action", "2/2", "2/2"], ["asked_questions", "1/1", "1/1"]]  # Part 5's recorded run, too
    assert count[-1] == "16 runs, 8 questions once each: a quick check, not a measurement."
    assert any(line.startswith("  Once Acme has my returned kettle from ORD-1001, how long") for line in count)
    assert patches[-2:] == [{"lesson": "see-what-it-did"}, {"lesson": "measure-it"}]
