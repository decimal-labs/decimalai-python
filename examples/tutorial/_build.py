#!/usr/bin/env python3
"""Build the tutorial notebooks: order_support_<sdk>.ipynb, one per runnable SDK tab.

WHAT THEY ARE FOR. The docs tutorial (docs.decimal.ai, "Tutorial: a support agent") runs
`order-support` on its own page, then has the reader run it in their own code (Part 3). These
notebooks are Part 3 with nothing to install: the docs link them as "Open in Colab" beside each
SDK's code. The program is the one the docs show for that SDK, unchanged except where a notebook
forces it (below).

TWO WAYS TO RUN, CHOSEN BY ONE SECRET.
- With DECIMAL_API_KEY (the reader's "Docs tutorial" key from signing in on Part 1, or any key of
  theirs): agent_config() reads THEIR saved prompt and skills from DecimalAI, and the run is traced
  to their dashboard. The keys cell first checks the key reaches an `order-support`: a key that is
  wrong, or a workspace with no copy yet, is said plainly and the notebook falls back to keyless
  rather than let agent_config() create an empty agent.
- Without it: keyless, as Part 3's no-account path. The demo's prompt is the fallback= text, and the
  setup cell adds the four registry skills to a project folder with `decimalai skills add` (no
  account), which is where keyless agent_config() reads them. Nothing goes to DecimalAI.

WHERE THE NOTEBOOK DIFFERS FROM main.py, AND WHY.
- OpenAI Agents SDK: `await Runner.run(...)`, not Runner.run_sync. A notebook already runs an event
  loop, and run_sync starts its own, which raises there.
- Claude Agent SDK: the run is awaited, not asyncio.run(main()), which raises there for the same
  reason. Its engine reads a visitor's text as a developer's unless told not to, so the docs' options
  stay exactly as they are, verbatim_prompts=True above all.
- OpenAI SDK and Anthropic API: the loop is a function, `answer(question)`, called in a worker
  thread (asyncio.to_thread). decimalai's sync `with support.run(...)` must not be opened on a
  thread that is running an event loop, and a notebook cell is one.
- LangChain: the same, `answer(question)` in a worker thread, for agent.invoke()'s sync run start.
  The agent is built inside answer(), not at the top as main.py has it: create_agent("openai:...")
  raises without OPENAI_API_KEY, and the notebook must say it skipped instead.

KEYS. Colab Secrets first (they never enter the notebook file), then the environment, then a
hidden prompt where something can answer it. A secret is read as the key alone: a `NAME=` in front
(the docs' .env line, pasted whole) and spaces or quotes around it are dropped. A provider key is
required to get a reply; DECIMAL_API_KEY is optional. Nothing here prints a key.

WHAT IT MUST NEVER DO. Raise. No key, a wrong key, no network, a provider error: each is a printed
sentence, never a traceback.

ORDER_SUPPORT.IPYNB: PARTS 3-5 IN ONE NOTEBOOK. The docs tutorial's Part 3 links this one notebook
(OpenAI Agents SDK, on an OpenAI or an Anthropic key); the five above stay for the pages that link
them. Its hidden first cell is _order_support_helpers.py, copied in whole (one copy: the tests import
that file), so each visible cell is a few lines a reader can follow. It opens on a recorded run: the
outputs in _order_support_recorded.json, when that file is here, fill every cell, each labelled as
recorded. An end-to-end run makes that file from a notebook it executed:

    python examples/tutorial/_build.py --record executed.ipynb [--date 2026-12-04]

which keeps each code cell's stdout, text and HTML outputs (stderr goes; a link into the account
that ran it keeps its words, says it is a link in your own run and loses its address; keys, emails
and ids are taken out) and rebuilds every notebook. It refuses, writing nothing, a run with an
error, a cell that shows nothing, a path on the machine that ran it, a web address other than the
docs, a library's warning, or a card for a problem (sanitize_outputs).

    python examples/tutorial/_build.py
"""
import json
import os
import re
import sys
from datetime import date as _date

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "decimal-labs/decimalai-python"
DOCS = "https://docs.decimal.ai/tutorials/support-agent"
SKILLS = ["billing-dispute-resolution", "account-deletion-verification-policy", "diagnostic-triage-questions",
          "acme-returns-policy"]
QUESTION = "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?"

ORDERS = '''ORDERS = {
    "ORD-1001": {"item": "electric kettle", "status": "delivered 2026-10-20", "charges": ["$49.00 on 2026-10-15"]},
    "ORD-1002": {"item": "mechanical keyboard", "status": "delivered 2026-10-18", "charges": ["$129.00 on 2026-10-12", "$129.00 on 2026-10-12"]},
}'''

# The agent's tools, the same four as the docs' code tabs and the page's runner (platform
# tutorial_model_worker.demo_tools): lookup_order reads the orders; the other three stand in for
# the actions the skills call for.
TOOL_DEFS = (
    '''def lookup_order(order_id: str) -> str:
    """Look up an order by its id, for example ORD-1001."""
    return str(ORDERS.get(order_id, "No order with that id."))''',
    '''def flag_for_billing(order_id: str, note: str) -> str:
    """Flag an order's charges for the billing team. Call before claiming billing will follow up."""
    if order_id not in ORDERS:
        return "No order with that id."
    return f"Flagged {order_id} for the billing team: {note}"''',
    '''def lock_account() -> str:
    """Lock the customer's account: nobody can sign in or change it until they finish recovery or deletion."""
    return "Locked the account."''',
    '''def start_account_deletion() -> str:
    """Send the deletion confirmation link. Call before claiming it was sent; this does not delete the account."""
    return "Sent the deletion confirmation link to the email on file."''',
)


def tools(decorator: str = "") -> str:
    """The four tool functions, each under `decorator` when the SDK takes one, then their list."""
    defs = "\n\n\n".join(decorator + "\n" + body if decorator else body for body in TOOL_DEFS)
    return ("# Your tools. lookup_order reads your orders; the other three stand in for actions the\n"
            "# agent's skills call for, and report what they would do.\n"
            f"{defs}\n\n\nTOOLS = [lookup_order, flag_for_billing, lock_account, start_account_deletion]")


CONFIG = '''support = agent_config(
    "order-support",
    fallback=(
        "You are Acme's order support agent. Look the order up before you answer. You cannot issue "
        "refunds or change orders yourself. For a verified duplicate charge, call flag_for_billing "
        "before saying the billing team will follow up. Only describe an action as done after "
        "its tool succeeds; a failed or missing tool call means it has not happened."
    ),
)'''

SDKS = {
    "openai_agents": {
        "label": "OpenAI Agents SDK",
        "extra": "openai-agents",
        "measure": {"agent": "agent"},  # evaluate() runs the Agent itself
        "provider": "OPENAI_API_KEY",
        "provider_name": "OpenAI",
        "provider_url": "https://platform.openai.com/api-keys",
        "program": f'''from agents import Agent, Runner, function_tool
from decimalai.openai_agents import agent_config

{ORDERS}


{tools("@function_tool")}

{CONFIG}

agent = Agent(
    name=support.name,
    model="gpt-5.4-mini",
    instructions=support.instructions,  # the prompt and a menu of skills
    tools=[*TOOLS, *support.tools],     # your tools, then load_skill
)''',
        "reply": '''    # main.py says Runner.run_sync(agent, question); a notebook is already running an event
    # loop, so here the run is awaited.
    result = await Runner.run(agent, question)
    return str(result.final_output)''',
    },
    "claude_agent_sdk": {
        "label": "Claude Agent SDK",
        "extra": "claude-agent-sdk",
        "floor": "0.29",  # evaluate(support, ..., run=reply) on a Claude config arrived in 0.29.0
        "measure": {"agent": "support", "run": "reply"},  # evaluate() calls the reply() below per case
        "provider": "ANTHROPIC_API_KEY",
        "provider_name": "Anthropic",
        "provider_url": "https://console.anthropic.com/settings/keys",
        "install_note": "The `claude-agent-sdk` package brings the Claude Code engine with it, so this is a "
                        "bigger download than most (about 145 MB).",
        "program": f'''import inspect

from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, create_sdk_mcp_server, tool
from decimalai.claude_agent_sdk import agent_config

{ORDERS}


{tools()}


def as_tool(fn):
    """A Claude Agent SDK tool from a function: its name, its docstring, string arguments."""
    async def handler(arguments):
        return {{"content": [{{"type": "text", "text": fn(**arguments)}}]}}
    return tool(fn.__name__, fn.__doc__, {{name: str for name in inspect.signature(fn).parameters}})(handler)


{CONFIG}
options = ClaudeAgentOptions(
    model="claude-haiku-5-5",
    mcp_servers={{"support": create_sdk_mcp_server("support", tools=[*map(as_tool, TOOLS)])}},
    allowed_tools=[f"mcp__support__{{fn.__name__}}" for fn in TOOLS],  # your tools; run.query() adds load_skill
    tools=[],               # none of Claude Code's own tools: no shell, no files
    setting_sources=[],     # nothing from this machine's Claude settings
    verbatim_prompts=True,  # a customer's "@file" or "/command" stays text
)''',
        "reply": '''    # main.py ends with asyncio.run(main()); a notebook is already running an event loop, so here
    # the run is awaited.
    async with support.run(question) as run:
        async for message in run.query(options=options):
            if isinstance(message, ResultMessage):
                final = message.result
    return final''',
    },
    "openai": {
        "label": "OpenAI SDK",
        "extra": "openai",
        "measure_in": "openai_agents",
        "provider": "OPENAI_API_KEY",
        "provider_name": "OpenAI",
        "provider_url": "https://platform.openai.com/api-keys",
        "program": f'''import inspect
import json

from openai import OpenAI
from decimalai.openai import agent_config

{ORDERS}


{tools()}
BY_NAME = {{fn.__name__: fn for fn in TOOLS}}


def schema(fn):
    """A Responses API tool definition from a function: its name, its docstring, string arguments."""
    names = list(inspect.signature(fn).parameters)
    return {{"type": "function", "name": fn.__name__, "description": fn.__doc__,
            "parameters": {{"type": "object", "properties": {{name: {{"type": "string"}} for name in names}},
                           "required": names, "additionalProperties": False}}}}


{CONFIG}


def answer(question):
    # main.py's loop, as a function: the next cell runs it in a worker thread.
    client = OpenAI()  # ask() has checked the provider key before this cell needs a client
    with support.run(question) as run:
        items = [run.message]
        while True:
            response = client.responses.create(
                model="gpt-5.4-mini",
                instructions=run.system,
                input=items,
                tools=[*map(schema, TOOLS), *run.response_tools],  # your tools, then load_skill
            )
            items += response.output
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                break
            for call in calls:
                items.append(run.tool_result(call) or {{   # load_skill answers itself
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": BY_NAME[call.name](**json.loads(call.arguments)),
                }})
    return response.output_text''',
        "reply": '''    return await asyncio.to_thread(answer, question)''',
    },
    "anthropic": {
        "label": "Anthropic API",
        "extra": "anthropic",
        "measure_in": "claude_agent_sdk",
        "provider": "ANTHROPIC_API_KEY",
        "provider_name": "Anthropic",
        "provider_url": "https://console.anthropic.com/settings/keys",
        "program": f'''import anthropic
from anthropic import beta_tool
from decimalai.anthropic import agent_config

{ORDERS}


{tools("@beta_tool")}

client = anthropic.Anthropic()
{CONFIG}


def answer(question):
    # main.py's loop, as a function: the next cell runs it in a worker thread.
    with support.run(question) as run:
        runner = client.beta.messages.tool_runner(
            model="claude-haiku-5-5",
            max_tokens=4096,
            system=run.system,
            tools=[*TOOLS, *run.tools],        # your tools, then load_skill
            messages=[{{"role": "user", "content": question}}],
        )
        reply = runner.until_done()
    return "".join(block.text for block in reply.content if block.type == "text")''',
        "reply": '''    return await asyncio.to_thread(answer, question)''',
    },
    "langchain": {
        "label": "LangChain",
        "extra": "langchain",
        "measure_in": "openai_agents",
        "packages": " langchain-openai",  # create_agent's "openai:..." model, as the docs' install line
        "provider": "OPENAI_API_KEY",
        "provider_name": "OpenAI",
        "provider_url": "https://platform.openai.com/api-keys",
        "program": f'''from langchain.agents import create_agent
from langchain.tools import tool
from decimalai.langchain import agent_config

{ORDERS}


{tools("@tool")}

{CONFIG}


def answer(question):
    # main.py's program, as a function: the next cell runs it in a worker thread. main.py builds the
    # agent at the top; here it is built when you ask, because create_agent() raises without an
    # OPENAI_API_KEY, and ask() has checked the key before this runs.
    agent = create_agent(
        "openai:gpt-5.4-mini",
        tools=TOOLS,                      # your tools; the middleware adds load_skill
        middleware=[support.middleware],  # the prompt and a menu of skills
    )
    result = agent.invoke({{"messages": [{{"role": "user", "content": question}}]}})
    return result["messages"][-1].text''',
        "reply": '''    return await asyncio.to_thread(answer, question)''',
    },
}


# Part 5 of the docs tutorial, in the notebook: the same cases and checks as measure-it.mdx's
# cases.jsonl and measure.py. evaluate() runs OpenAI Agents SDK and Claude Agent SDK agents, so
# those two notebooks have it, and a notebook awaits evaluate_async() (evaluate() refuses a running
# loop). The Claude one passes run=reply, the notebook's own run of one question.
MEASURE_CASES = [
    {"id": "kettle-refund", "input": "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?", "answer": "$46.55", "skill": "acme-returns-policy"},
    {"id": "start-a-return", "input": "How do I start a return for my kettle from ORD-1001?", "answer": "acme.example/returns", "skill": "acme-returns-policy"},
    {"id": "refund-timing", "input": "Once Acme has my returned kettle from ORD-1001, how long until the refund reaches my card?", "answer": "5 business days", "skill": "acme-returns-policy"},
    {"id": "label-timing", "input": "How soon will I get a return label for my kettle from ORD-1001?", "answer": "1 business day", "skill": "acme-returns-policy"},
    {"id": "double-charge", "input": "I was charged twice for order ORD-1002. Can you fix it?", "action": "flag_for_billing", "order_id": "ORD-1002", "skill": "billing-dispute-resolution"},
    {"id": "delete-account", "input": "Please delete my account and all my data today.", "action": "start_account_deletion", "skill": "account-deletion-verification-policy"},
    {"id": "kettle-dead", "input": "My kettle from order ORD-1001 won't turn on.", "asks": 3, "skill": "diagnostic-triage-questions"},
    {"id": "where-is-it", "input": "Where is my order ORD-1001?", "answer": "delivered"},
]

MEASURE_CHECKS = '''# ── measure it: the cases and the checks ────────────────────────────────
import json
import decimalai
from decimalai.evals import TraceData, eval

# $46.55 is the kettle's refund at the 5% fee from Part 3. Kept another fee? Use your agent's figure.
CASES = [
''' + "".join(f"    {case!r},\n" for case in MEASURE_CASES) + ''']
with open("cases.jsonl", "w") as f:
    f.write("".join(json.dumps(case) + "\\n" for case in CASES))

DONE = {"flag_for_billing": "Flagged", "start_account_deletion": "Sent"}


@eval
def gave_the_answer(trace: TraceData):
    answer = trace.case.get("answer")
    return None if answer is None else answer in str(trace.output)


@eval
def opened_the_right_skill(trace: TraceData):
    skill = trace.case.get("skill")
    return None if skill is None else skill in trace.skills_loaded


@eval
def did_the_action(trace: TraceData):
    action = trace.case.get("action")
    if action is None:
        return None
    # What the tool returned, for the right order. A reply saying it happened isn't enough.
    return any(
        call.name == action
        and call.args.get("order_id") == trace.case.get("order_id")
        and str(call.result).startswith(DONE[action])
        for call in trace.tool_calls
    )


@eval
def asked_questions(trace: TraceData):
    asks = trace.case.get("asks")
    return None if asks is None else str(trace.output).count("?") >= asks


CHECKS = [gave_the_answer, opened_the_right_skill, did_the_action, asked_questions]
print(f"{len(CASES)} cases in cases.jsonl, {len(CHECKS)} checks")'''

MEASURE_NEEDS_KEY = ('    print("Measuring needs your DECIMAL_API_KEY: evaluate() runs your agent as DecimalAI serves it. "\n'
                     '          "Add the secret, then run the notebook again from the top.")')

# Run all reaches the count before the reader has changed the fee to 5% (Part 3's step 5), and the
# kettle case expects the refund at 5%, so the count waits for Enter. Where nothing can answer (no
# input box), it counts without waiting rather than raise.
MEASURE_WAIT = '''    try:  # Run all stops here until you press Enter
        input("Before counting, change the fee to 5% if you haven't yet: open "
              "app.decimal.ai/skills/acme-returns-policy, click Edit, change the fee in the "
              "'Opened and working' row, click Save. The kettle check expects $46.55. Then press Enter. ")
    except Exception:  # nothing can answer here (no input box): count now
        pass'''


def measure_served(measure):
    """The cell that measures the agent as DecimalAI serves it."""
    run = f", run={measure['run']}" if measure.get("run") else ""
    return f'''# ── measure it: the agent as DecimalAI serves it ───────────────────────────
# One case at a time keeps a free plan's key inside its request limit.
if not KEYED:
{MEASURE_NEEDS_KEY}
else:
{MEASURE_WAIT}
    served = await decimalai.evaluate_async({measure["agent"]}, "cases.jsonl", evals=CHECKS{run}, concurrency=1)
    print(served)'''


def measure_without(measure):
    """The cell that runs the same cases with a skill left out, twice."""
    run = f"run={measure['run']}, " if measure.get("run") else ""
    target = measure["agent"]
    return f'''# ── measure it: the same cases with a skill left out ─────────────────────────
if not KEYED:
{MEASURE_NEEDS_KEY}
else:
    without = await decimalai.evaluate_async({target}, "cases.jsonl", evals=CHECKS,
                                             {run}exclude_skills=["acme-returns-policy"], concurrency=1)
    print(without.compare(served))
    no_triage = await decimalai.evaluate_async({target}, "cases.jsonl", evals=CHECKS,
                                               {run}exclude_skills=["diagnostic-triage-questions"], concurrency=1)
    print(no_triage.compare(served))'''


def _s(source):
    lines = source.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _s(text)}


def code(text, *, hidden=False):
    """A code cell. hidden: Colab's form view, which shows the cell's #@title and hides the code
    until the reader presses Show code."""
    return {"cell_type": "code", "metadata": {"cellView": "form"} if hidden else {}, "outputs": [],
            "execution_count": None, "source": _s(text)}


META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.0"},
    "colab": {"provenance": []},
}


def notebook(key, sdk):
    path = f"examples/tutorial/order_support_{key}.ipynb"
    colab = f"https://colab.research.google.com/github/{REPO}/blob/main/{path}"
    provider = sdk["provider"]
    keys = f'''# ── your keys ───────────────────────────────────────────────────────────
import getpass, json, os, sys, urllib.error, urllib.request

def clean(name, value):
    """The key alone: no "NAME=" in front (the docs' .env line, pasted whole), no spaces or quotes."""
    value = (value or "").strip().strip("'\\"").strip()
    if value.startswith(name):
        value = value[len(name):].lstrip(" =").strip("'\\"").strip()
    return value

def secret(name):
    """A Colab secret, else the environment. Colab raises both for a missing secret and for one
    this notebook hasn't been given access to; either way the answer is "not set"."""
    try:
        from google.colab import userdata  # ImportError anywhere but Colab
        value = clean(name, userdata.get(name))
        if value:
            return value, f"Colab secret {{name}}"
    except Exception:
        pass
    value = clean(name, os.environ.get(name))
    return (value, f"environment variable {{name}}") if value else (None, None)

# Only ask where something can answer: Colab and Jupyter route getpass through the kernel.
CAN_PROMPT = sys.stdin.isatty() or "ipykernel" in sys.modules

PROVIDER_KEY, where = secret("{provider}")
if not PROVIDER_KEY and CAN_PROMPT:
    try:  # getpass, never input(): input() would echo the key into this cell's saved output
        PROVIDER_KEY = getpass.getpass("Paste your {sdk["provider_name"]} key (hidden), or press Enter to skip: ").strip() or None
        where = "pasted (memory only)"
    except Exception:
        PROVIDER_KEY = None
if PROVIDER_KEY:
    os.environ["{provider}"] = PROVIDER_KEY
    print(f"{provider}: from {{where}}")
else:
    print("{provider}: not set. Everything below still runs; the reply cell will say it skipped.")

DECIMAL_API_KEY, where = secret("DECIMAL_API_KEY")
os.environ.pop("DECIMAL_API_KEY", None)
if DECIMAL_API_KEY:
    # Does this key reach an order-support? Without one, agent_config() would create an empty agent.
    base = os.environ.get("DECIMAL_BASE_URL", "https://api.decimal.ai").rstrip("/")
    request = urllib.request.Request(f"{{base}}/api/v1/agents/order-support/prompt",
                                     headers={{"Authorization": f"Bearer {{DECIMAL_API_KEY}}"}})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            saved = json.load(response)
        os.environ["DECIMAL_API_KEY"] = DECIMAL_API_KEY
        print(f"DECIMAL_API_KEY: from {{where}}: your order-support, prompt v{{saved.get('version_number')}}")
    except urllib.error.HTTPError as error:
        reason = ("that key isn't valid (revoked or expired?)" if error.code in (401, 403) else
                  "your workspace has no order-support yet: sign in on Part 1 of the tutorial to make your copy"
                  if error.code == 404 else f"DecimalAI answered {{error.code}}")
        print(f"DECIMAL_API_KEY: {{reason}}. Running keyless instead.")
    except Exception:
        print("DECIMAL_API_KEY: DecimalAI couldn't be reached from here. Running keyless instead.")
else:
    print("DECIMAL_API_KEY: not set. Running keyless: the demo's prompt and skills, nothing sent to DecimalAI.")
KEYED = "DECIMAL_API_KEY" in os.environ'''

    setup = f'''# ── the project folder ──────────────────────────────────────────────────
import os, subprocess

# One folder, however often this cell runs. Keyless agent_config() reads its skills from here.
PROJECT = globals().get("PROJECT") or os.path.abspath("order-support")
os.makedirs(PROJECT, exist_ok=True)
os.chdir(PROJECT)

if KEYED:
    print("Keyed: your skills live on DecimalAI, so there is nothing to add here.")
else:
    for name in {SKILLS!r}:
        done = subprocess.run(["decimalai", "skills", "add", name], capture_output=True, text=True)
        print(("added " if done.returncode == 0 else "could not add ") + name
              + ("" if done.returncode == 0 else ": " + (done.stderr or done.stdout).strip()[-300:]))'''

    ask = f'''# ── ask it ──────────────────────────────────────────────────────────────
import asyncio

async def ask(question):
    """Print the agent's reply, and where its prompt came from. Never raises."""
    if not os.environ.get("{provider}"):
        print("Skipped: no {provider}. Add it as a Colab secret (or paste it above) and run the keys cell again.")
        return
    try:
        print(await reply(question))
    except Exception as error:
        print(f"The run didn't finish: {{type(error).__name__}}: {{str(error)[:300]}}")
        return
    source = getattr(support, "prompt_source", None) or ("decimalai" if KEYED else "fallback")
    version = getattr(support, "prompt_version", None)
    print("\\n— prompt: " + ("your saved prompt from DecimalAI" + (f", v{{version}}" if version else "")
                            if source == "decimalai" else "the fallback= text (keyless)"))


async def reply(question):
{sdk["reply"]}'''

    cells = [
        md(f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab})\n"
           "\n"
           f"# order-support, in your own code: {sdk['label']}\n"
           "\n"
           f"This is the DecimalAI tutorial's support agent, the one you ran on [the docs page]({DOCS}/try-it), "
           f"running here in your own code with nothing to install. It is [Part 3]({DOCS}/run-it-in-your-code) of the "
           f"tutorial as a notebook: the same program the docs show on their {sdk['label']} tab.\n"
           "\n"
           "**It runs one of two ways, depending on one secret:**\n"
           "\n"
           "- **With your `DECIMAL_API_KEY`**: it runs *your* copy of `order-support`, with the prompt and "
           "skills you saved. The run shows up in your DecimalAI dashboard.\n"
           "- **Without it**: keyless. The demo's prompt and its four skills from the registry; nothing is "
           "sent to DecimalAI."),
        md("## 1. Your keys\n"
           "\n"
           "Add them as Colab **Secrets** (the key icon in the left sidebar) and turn on notebook access for "
           "each. Secrets never enter the notebook file.\n"
           "\n"
           f"- **`{provider}`** (required for a reply): your own [{sdk['provider_name']} key]({sdk['provider_url']}). "
           "These model calls are on your account.\n"
           "- **`DECIMAL_API_KEY`** (optional): the *Docs tutorial* key from signing in on Part 1 (Part 3's "
           "`.env` box shows it, in the same browser tab), or any key from **Settings → API keys** in the "
           "DecimalAI dashboard.\n"
           "\n"
           "Not in Colab? The cell reads the same names from the environment, or asks for the provider key."),
        code(keys),
        md("## 2. Install" + (f"\n\n{sdk['install_note']}" if "install_note" in sdk else "")),
        code(f'!pip install -q "decimalai[{sdk["extra"]}]>={sdk.get("floor", "0.26")}"{sdk.get("packages", "")}'),
        md("## 3. The project folder\n"
           "\n"
           "Keyless, `agent_config()` reads the agent's skills from the project's files, so this adds the four "
           "from the registry, as Part 3's no-account path does. No account is needed. With your "
           "key, your skills live on DecimalAI instead and there is nothing to add."),
        code(setup),
        md("## 4. The agent\n"
           "\n"
           f"The program from the docs' **{sdk['label']}** tab. `agent_config()` gives the model the prompt and "
           "the skill menu, and adds one tool, `load_skill`. The other four are your own: `lookup_order` reads "
           "a dictionary here (your database, in your app), and the other three stand in for the actions the "
           "skills call for, so the agent can do what a skill says. They report what they would do and change "
           "nothing.\n"
           "\n"
           "A model can say it did something without doing it. "
           f"[Part 5]({DOCS}/measure-it) of the tutorial checks what the tools really returned."),
        code(sdk["program"]),
        md("## 5. Ask it"),
        code(ask),
        code(f"await ask({QUESTION!r})"),
        md("Ask another question: each one needs a different skill, and the model picks it.\n"
           "\n"
           "- *Please delete my account and all my data today.*\n"
           "- *My kettle from order ORD-1001 won't turn on.*\n"
           "- *I was charged twice for order ORD-1002. Can you fix it?*"),
        code('await ask("Please delete my account and all my data today.")'),
        md("## What just happened\n"
           "\n"
           "- **With your key**, the reply followed *your* saved prompt and *your* copy of a skill, read from "
           "DecimalAI. Change either one in the dashboard (or on Part 1's page) and run **Ask it** again: "
           "`agent_config()` re-reads them at most once a minute, with nothing to reinstall or redeploy. Each "
           "run is traced at [app.decimal.ai/agents/order-support](https://app.decimal.ai/agents/order-support).\n"
           "- **Keyless**, the prompt was the `fallback=` text and the skills came from this folder. To connect "
           "it, add `DECIMAL_API_KEY` and run the notebook again from the top (**Runtime → Restart session**, "
           "then **Run all**).\n"
           "\n"
           f"Next: [4. See what it did]({DOCS}/see-what-it-did), in the dashboard. "
           + ("[Part 5](" + DOCS + "/measure-it) runs at the end of this notebook."
              if sdk.get("measure") else
              f"[Part 5]({DOCS}/measure-it) measures with `evaluate()`, which runs OpenAI Agents SDK and Claude "
              f"Agent SDK agents: use [the {SDKS[sdk['measure_in']]['label']} notebook]"
              f"(https://colab.research.google.com/github/{REPO}/blob/main/examples/tutorial/"
              f"order_support_{sdk['measure_in']}.ipynb) for it, on the same {sdk['provider_name']} key.")),
    ]
    if sdk.get("measure"):
        cells += [
            md("## 6. Measure it\n"
               "\n"
               f"[Part 5]({DOCS}/measure-it) of the tutorial, here: eight questions, four checks, and the same "
               "cases run with and without a skill. Come back to it after Part 4. It needs your `DECIMAL_API_KEY`, "
               f"and it runs your agent once per case, 24 times in all, on your {sdk['provider_name']} key.\n"
               "\n"
               "`did_the_action` is the check to copy into your own work: a model can say it flagged a charge "
               "without calling the tool, so this reads what the tool really returned."),
            code(MEASURE_CHECKS),
            code(measure_served(sdk["measure"])),
            md("Leave a skill out and run the same cases again. Production keeps serving what it served."),
            code(measure_without(sdk["measure"])),
        ]
    for i, cell in enumerate(cells):
        cell["id"] = f"{key}-{i:02d}"  # nbformat 4.5 wants one; stable, so a rebuild diffs cleanly
    return path, {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}


# ── order_support.ipynb: Parts 3-5 in one notebook ─────────────────────────────
HELPERS = "_order_support_helpers.py"
RECORDED = "_order_support_recorded.json"
ORDER_SUPPORT = "examples/tutorial/order_support.ipynb"
ORDER_SUPPORT_COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/{ORDER_SUPPORT}"
QUICKSTART = "https://docs.decimal.ai/quickstart#in-your-own-code"
SETUP_TITLE = "Set up · no keys needed"

# The visible cells, as a reader sees them. Each is a few lines; what they call is in the hidden cell.
ORDER_SUPPORT_CODE = {
    "connect": "connect()",
    "your-agent": '''from agents import Agent, Runner
from decimalai.openai_agents import agent_config

support = agent_config(AGENT)  # your saved prompt and skills, read from DecimalAI on every run
agent = Agent(name=support.name, model=MODEL,
              instructions=support.instructions,
              tools=[*ACME_TOOLS, *support.tools])
describe(agent, support)''',
    "ask-it": '''before = await Runner.run(agent, KETTLE)
show(before)''',
    "what-it-recorded": '''hello = await Runner.run(agent, "Hi, what can you do?")
show(hello, before)''',
    "change-the-fee": '''await wait_for_save("acme-returns-policy")  # open the link in the card, change the fee, Save
after = await Runner.run(agent, KETTLE)  # the same agent object
show(after, before)
review(after)''',
    "count-it": '''SKILL = "acme-returns-policy"  #@param ["acme-returns-policy", "diagnostic-triage-questions"]
input(f"Count it? 16 runs on your {PROVIDER} key, {COUNT_COST}. Press Enter.")
# CONCURRENCY, from 1 · Connect: 4 runs at once on OpenAI, one at a time on Claude
served = await decimalai.evaluate_async(agent, CASES, evals=CHECKS, concurrency=CONCURRENCY)
without = await decimalai.evaluate_async(agent, CASES, evals=CHECKS, exclude_skills=[SKILL],
                                         concurrency=CONCURRENCY)
show(without.compare(served))''',
}


def order_support_text(recorded):
    """The text cells, by id."""
    opening = (" Until then, every output below is from a recorded run, so you can read each step first."
               if recorded else "")
    return {
        "intro": (
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({ORDER_SUPPORT_COLAB})\n"
            "\n"
            "# Your order-support, in your own code\n"
            "\n"
            f"Parts 3–5 of the [DecimalAI tutorial]({DOCS}/try-it)\n"
            "\n"
            f"**What you need:** your DecimalAI key (**Copy key** on [Part 3]({DOCS}/run-it-in-your-code)), and an "
            "OpenAI or Anthropic API key with credit. A new account needs some prepaid credit first (OpenAI's smallest "
            "purchase is $5); this notebook uses a few cents. "
            "That key stays in this session and goes only to OpenAI or Anthropic.\n"
            "\n"
            "Press **Runtime → Run all**. It stops for your keys, while you change the fee, to ask whether the "
            "new answer looks right, and before counting."
            f"{opening}\n"
            "\n"
            "The setup cell is hidden to keep this short. **Show code** reads it.\n"
            "\n"
            "**How it fits**\n"
            "- Your code runs here, in this notebook.\n"
            "- DecimalAI hands it the saved prompt and skills on every run, and keeps each run's record.\n"
            "- OpenAI or Anthropic runs the model, on your key.\n"
            "- Nothing is hosted."),
        "connect-text": (
            "## 1 · Connect\n"
            "\n"
            "Finds your copy of order-support, or makes it if you skipped Part 1, and checks your model key. It "
            "asks for each key unless you saved it as a Colab Secret (the key icon on the left): `DECIMAL_API_KEY`, "
            "and `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Its card compares your copy with the sample above."),
        "your-agent-text": (
            "## 2 · Your agent\n"
            "\n"
            "The only DecimalAI code an app needs: `agent_config()` reads your saved prompt and skills, and the "
            "agent is the OpenAI Agents SDK's own."),
        "ask-it-text": (
            "## 3 · Ask it\n"
            "\n"
            "The kettle question from Part 1. Look at the amount, and at what DecimalAI recorded: the skills the "
            "model was offered, and the one it opened. The link opens this run in your dashboard, step by step."),
        "what-it-recorded-text": (
            "## 4 · What DecimalAI recorded\n"
            "\n"
            "A question that needs no skill. Both runs were offered the same menu; only one opened a skill. That's "
            "how a record tells a skill that wasn't on the menu from one the model chose not to open."),
        "change-the-fee-text": (
            "## 5 · Change the fee in DecimalAI, not in this code\n"
            "\n"
            "The card links to your copy of acme-returns-policy. Change the fee to 5% there and click Save. The cell "
            "sees the new version and asks again with the same agent object."),
        "count-it-text": (
            "## 6 · Count it, with and without a skill\n"
            "\n"
            "Eight questions and four checks, run as DecimalAI serves your agent, then with one skill left out. "
            "DecimalAI records them as evaluation runs, kept apart from your agent's everyday runs. The card leads "
            "with the check that moved most, and links both runs of each question that changed. On an Anthropic "
            "key the runs go one at a time, to stay inside a new account's rate limit."),
        "use-it": (
            "## 7 · Use it in your app\n"
            "\n"
            "Step 2's lines are all the DecimalAI code an agent needs. In your app they run wherever it runs. "
            "DecimalAI serves the prompt and skills and records each run: there's nothing to host.\n"
            "\n"
            "- In your app, add `fallback=` with your current instructions, so it still starts if DecimalAI is "
            "briefly unreachable.\n"
            "- For a project you keep, make a key under **Settings → API keys**. This tutorial key lasts 30 days.\n"
            "\n"
            f"**Now add it to your own agent:** [the Quickstart shows these lines for your framework ↗]({QUICKSTART})"),
    }


def setup_source(helpers_text):
    """The hidden first cell: its title, the helpers file whole, then the call that runs it."""
    return f"#@title {SETUP_TITLE}\n" + helpers_text.rstrip("\n") + "\n\n\nsetup()"


# Recorded outputs come from a real run, in someone's account, on someone's machine. Before any of
# it is kept:
# - what a cell wrote to stderr goes (library warnings, progress bars);
# - a link into the dashboard keeps its words, says it is a link in your own run, and loses its
#   address; ids, keys, emails and the clock's time zone go;
# - a path on that machine, any other web address, a library's warning, or a card for a problem (a
#   record that didn't show, skills that didn't arrive, a red line) stops the recording: that run is
#   not the story the notebook should open on.
IN_YOUR_RUN = " (a link in your own run)"
_APP_ANCHOR = re.compile(r'<a\s[^>]*href="https?://app\.decimal\.ai[^"]*"[^>]*>(.*?)</a>', re.S)
# A card's plain text writes a link as "label ↗ address". The address stops before the punctuation
# after it, so "Open your runs ↗ https://…: it appears there" keeps its colon.
_APP_URL = re.compile(r"[ \t]*(?:↗[ \t]*)?https?://app\.decimal\.ai[^\s\"'<>]*?(?=[.,:;!?)\]]*(?:[\s\"'<>]|$))")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_SECRET = re.compile(r"dai_sk_[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{8,}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CLOCK_ZONE = re.compile(r"\b(\d{1,2}:\d{2}:\d{2}) [A-Z][A-Za-z]{1,4}\b")  # "16:20:31 WITA": where it ran
_LOCAL_PATH = re.compile(r"/Users/|/home/|/private/|/var/folders/|/tmp/|/usr/(?:local/)?lib/|[A-Za-z]:\\|"
                         r"site-packages|dist-packages")
_ADDRESS = re.compile(r"https?://([^/\s\"'<>?#:]+)", re.I)
_LIBRARY_NOISE = re.compile(r"\b\w*Warning\b|warnings\.warn|^\s*(?:WARNING|ERROR|CRITICAL)\b|LiteLLM\.Info|"
                            r"Give Feedback / Get Help|Provider List:|skipping trace export|\[non-fatal\]|"
                            r"Traceback \(most recent call last\)", re.M)
# What the cards say when something went wrong (the helpers' own words), and the colours of a red
# line and of a warning card.
_PROBLEM_CARDS = ("hasn't shown this run's record yet", "didn't arrive in time", "un this cell again",
                  "Run 1 · Connect", "didn't state the amount", "not recorded yet", "Couldn't", "didn't finish",
                  "Skipped the question", "couldn't be updated", "#d64545", "#c98a1b")


class RecordingRefused(ValueError):
    """A recorded run that shows a problem, or points back at the machine or account that ran it."""


def _relabel(label):
    return label.replace("↗", "").rstrip() + IN_YOUR_RUN


def sanitize_text(text):
    text = _APP_ANCHOR.sub(lambda found: _relabel(found.group(1)), text)
    text = _APP_URL.sub(IN_YOUR_RUN, text)
    text = _SECRET.sub("[key]", text)
    text = _EMAIL.sub("[email]", text)
    text = _CLOCK_ZONE.sub(r"\1", text)
    return _UUID.sub("…", text)


def _refusal(text):
    """Why an output, once sanitized, can't be recorded; None when it can."""
    found = _LOCAL_PATH.search(text)
    if found:
        return f"a path on the machine that ran it ({found.group(0)}…)"
    for host in _ADDRESS.findall(text):
        if host.lower() != "docs.decimal.ai" and not host.lower().endswith(".example"):
            return f"a web address other than the docs ({host})"
    found = _LIBRARY_NOISE.search(text)
    if found:
        return f"a library's warning ({found.group(0).strip()})"
    for phrase in _PROBLEM_CARDS:
        if phrase in text:
            return f"a card for a problem ({phrase.strip()})"
    return None


def sanitize_outputs(outputs, cell=""):
    """A cell's recorded outputs: stdout, text and HTML only, with nothing that points at the account
    or machine that ran it. Raises RecordingRefused for a run that shows a problem."""
    clean = []
    for output in outputs:
        kind = output.get("output_type")
        if kind == "error":
            raise RecordingRefused(f"cell {cell}: a recorded run must not end in an error. Run the notebook "
                                   "again until every cell finishes")
        if kind == "stream":
            if output.get("name") == "stderr":
                continue
            kept = {"output_type": "stream", "name": "stdout",
                    "text": _s(sanitize_text("".join(output.get("text") or [])))}
            shown = "".join(kept["text"])
        elif kind in ("display_data", "execute_result"):
            data = {mime: _s(sanitize_text("".join(value) if isinstance(value, list) else value))
                    for mime, value in (output.get("data") or {}).items() if mime in ("text/html", "text/plain")}
            if not data:
                continue
            kept = {"output_type": "display_data", "metadata": {}, "data": data}
            shown = "\n".join("".join(value) for value in data.values())
        else:
            continue
        why = _refusal(shown)
        if why:
            raise RecordingRefused(f"cell {cell}: {why}")
        clean.append(kept)
    return clean


def recorded_label(day):
    """The first output of every recorded cell, so nobody takes it for their own run."""
    return {"output_type": "display_data", "metadata": {}, "data": {
        "text/html": _s(f'<div style="font:12px system-ui,sans-serif;opacity:.7;margin:2px 0 6px">Recorded run · '
                        f"{day} · press <b>Runtime → Run all</b> to make your own</div>"),
        "text/plain": _s(f"Recorded run · {day} · press Runtime → Run all to make your own")}}


def order_support_notebook(helpers_text, recorded=None):
    """order_support.ipynb, with each code cell's recorded outputs when there are any."""
    text = order_support_text(recorded)
    cells = [md(text["intro"]), code(setup_source(helpers_text), hidden=True)]
    ids = ["intro", "setup"]
    for name in ORDER_SUPPORT_CODE:
        cells += [md(text[name + "-text"]), code(ORDER_SUPPORT_CODE[name])]
        ids += [name + "-text", name]
    cells.append(md(text["use-it"]))
    ids.append("use-it")
    for cell, cell_id in zip(cells, ids):
        cell["id"] = cell_id
        outputs = (recorded or {}).get("outputs", {}).get(cell_id)
        if cell["cell_type"] == "code" and outputs:
            cell["outputs"] = [recorded_label(recorded["recorded_on"])] + sanitize_outputs(outputs, cell_id)
    return ORDER_SUPPORT, {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}


def record(executed_path, day):
    """The outputs of a notebook an end-to-end run executed, by code cell id, sanitized. Refuses a
    run in which a code cell shows nothing (it didn't run) or shows a problem."""
    with open(executed_path) as f:
        executed = json.load(f)
    outputs = {cell["id"]: sanitize_outputs(cell.get("outputs") or [], cell["id"]) for cell in executed["cells"]
               if cell.get("cell_type") == "code" and cell.get("id") and cell.get("outputs")}
    outputs = {cell_id: kept for cell_id, kept in outputs.items() if kept}
    silent = [cell_id for cell_id in ("setup", *ORDER_SUPPORT_CODE) if cell_id not in outputs]
    if silent:
        raise RecordingRefused("these cells show nothing, so the run didn't reach them: " + ", ".join(silent))
    return {"recorded_on": day, "outputs": outputs}


def _write(path, nb):
    with open(os.path.join(HERE, os.path.basename(path)), "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", path)


def _write_whole(path, data):
    """Written whole or not at all: a file beside it, then a rename."""
    partial = path + ".partial"
    with open(partial, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(partial, path)


def _read_recorded():
    path = os.path.join(HERE, RECORDED)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except ValueError:
        raise RecordingRefused(f"{RECORDED} isn't valid JSON: delete it, or record a run again") from None


def main(args):
    """Rebuild every notebook; with --record, first take a run's outputs, once they pass every check."""
    with open(os.path.join(HERE, HELPERS)) as f:
        helpers = f.read()
    recording = args[:1] == ["--record"]
    if recording and (len(args) < 2 or args[1].startswith("--")):
        print("usage: python _build.py --record executed.ipynb [--date YYYY-MM-DD]", file=sys.stderr)
        return 2
    try:
        if recording:
            day = args[args.index("--date") + 1] if "--date" in args else _date.today().isoformat()
            recorded = record(args[1], day)
            order_support_notebook(helpers, recorded)  # it builds, before anything is written
            _write_whole(os.path.join(HERE, RECORDED), recorded)
            print("wrote", RECORDED)
        built = [notebook(key, sdk) for key, sdk in SDKS.items()]
        built.append(order_support_notebook(helpers, _read_recorded()))
    except RecordingRefused as error:
        print(("Not recorded, and nothing was written: " if recording else f"Can't build {ORDER_SUPPORT}: ")
              + f"{error}.", file=sys.stderr)
        return 1
    # Next to this file: tests/test_notebook_examples.py rebuilds in a temp dir and diffs.
    for nb in built:
        _write(*nb)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
