#!/usr/bin/env python3
"""Build the order-support Colabs with python examples/tutorial/_build.py."""

import json
from pathlib import Path
from textwrap import indent

from _part3_frameworks import FRAMEWORKS

HERE = Path(__file__).resolve().parent
REPO = "decimal-labs/decimalai-python"
DOCS = "https://docs.decimal.ai/tutorials/support-agent"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/examples/tutorial"

QUESTION = (
    "I opened my kettle from ORD-1001 and it works, but I don't want it. "
    "How much do I get back if I return it?"
)

LOOKUP_ORDER = '''def lookup_order(order_id: str) -> str:
    """Look up an Acme order by its ID."""
    if order_id == "ORD-1001":
        return "Electric kettle, delivered. Charged $49.00."
    return "No order with that ID."'''

OPENAI_AGENTS = {
    "title": "OpenAI Agents SDK",
    "install": '"decimalai[openai-agents]==0.29.5" "openai-agents==0.26.2" "openai==3.63.0"',
    "provider_key": "OPENAI_API_KEY",
    "eval_target": "agent",
    "agent": '''from agents import Agent, Runner, function_tool
from decimalai.openai_agents import agent_config

tools = [function_tool(lookup_order)]  # the app's existing tools
support = agent_config(AGENT_NAME)     # DecimalAI's prompt and skills

agent = Agent(
    name=AGENT_NAME,
    model="gpt-5.4-mini",
    instructions=support.instructions,
    tools=[*tools, *support.tools],
)''',
    "ask": '''result = await Runner.run(agent, question)
return result.final_output''',
    "reuse": (
        "Keep your model, tools, and runner. Add the `agent_config()` import and call, use its "
        "`instructions`, and append its tools to yours."
    ),
}

# Excerpt from the tutorial's recorded OpenAI Agents SDK run on December 3, 2026.
RECORDED_REPLY = (
    "**Recorded example · December 3, 2026**\n\n"
    "This earlier tutorial run used a 10% restocking fee. Your answer uses the fee on your copy.\n\n"
    "> You’d get $44.10 back after the 10% restocking fee.\n"
    ">\n"
    "> Start the return at acme.example/returns with your order number ORD-1001."
)

OPEN_TRACES = '''from urllib.parse import quote

from IPython.display import Markdown, display
import decimalai

decimalai.flush()
trace_url = f"https://app.decimal.ai/agents/{quote(AGENT_NAME, safe='')}/traces"
display(Markdown(f"[Open your agent’s traces]({trace_url})"))'''

RERUN = '''# @title Refund comparison
import decimalai

FEE_SAVED = False  # @param {type:"boolean"}

if FEE_SAVED:
    after = await ask(QUESTION)
    decimalai.flush()
    print(f"Before\\n{before}\\n\\nAfter\\n{after}")'''

EVAL_CASES = '''from decimalai.evals import TraceData

cases = [
    {"id": "kettle-refund", "input": QUESTION, "answer": "$46.55"},
    {"id": "start-a-return", "input": "How do I start a return for my kettle from ORD-1001?",
     "answer": "acme.example/returns"},
    {"id": "refund-timing", "input": "Once Acme has my returned kettle from ORD-1001, how long until the refund reaches my card?",
     "answer": "5 business days"},
    {"id": "label-timing", "input": "How soon will I get a return label for my kettle from ORD-1001?",
     "answer": "1 business day"},
]


def gave_the_answer(trace: TraceData):
    return trace.case["answer"].lower() in str(trace.output).lower()


def opened_the_right_skill(trace: TraceData):
    return "acme-returns-policy" in trace.skills_loaded'''

META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.0"},
    "colab": {"provenance": []},
}


def markdown(cell_id, text):
    return {
        "id": cell_id,
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(cell_id, text):
    return {
        "id": cell_id,
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def evaluation_cells(framework):
    part_5_title = "## Part 5 · Measure it\n\n"
    eval_target = framework.get("eval_target")
    if not eval_target:
        return [markdown(
            "part-5",
            part_5_title
            + f"[Explore the example results]({DOCS}/measure-it), or run the evaluation in the "
            + f"[OpenAI Agents SDK Colab]({COLAB}/order_support.ipynb#scrollTo=part-5) or "
            + f"[Claude Agent SDK Colab]({COLAB}/order_support_claude_agent_sdk.ipynb#scrollTo=part-5).",
        )]

    eval_runner = framework.get("eval_runner", "")
    return [
        markdown(
            "part-5",
            part_5_title + f"[Part 5]({DOCS}/measure-it) compares four return questions with and without "
            "`acme-returns-policy`.\n\n"
            "### Evaluation cases\n\n"
            "If you used another fee, update the first expected answer.",
        ),
        code("eval-cases", EVAL_CASES),
        markdown(
            "compare-evals-text",
            "### Compare with and without the skill\n\n"
            "Run the cases cell above, then check `RUN_EVALUATION` and run this cell. "
            "It makes eight agent runs and links changed results to their traces.",
        ),
        code(
            "compare-evals",
            f'''# @title Evaluation comparison
import decimalai

RUN_EVALUATION = False  # @param {{type:"boolean"}}

if RUN_EVALUATION:
    checks = [gave_the_answer, opened_the_right_skill]
    served = await decimalai.evaluate_async({eval_target}, cases, evals=checks, concurrency=1{eval_runner})
    without = await decimalai.evaluate_async(
        {eval_target}, cases, evals=checks, exclude_skills=["acme-returns-policy"], concurrency=1{eval_runner},
    )
    print(without.compare(served))''',
        ),
    ]


def notebook(filename, framework, *, recorded=False):
    colab = f"{COLAB}/{filename}"
    title = framework["title"]
    key = framework["provider_key"]
    reuse = framework["reuse"]
    cells = [
        markdown(
            "intro",
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab})\n\n"
            f"# Order support · {title}\n\n"
            "## Part 3 · Run it in your code\n\n"
            f"Run one question from Python using your [Part 1 copy]({DOCS}/try-it).",
        ),
        markdown("setup-text", "## Set up"),
        code("setup", f'%pip install -q {framework["install"]}'),
        markdown(
            "connect-text",
            "## Connect\n\n"
            f"Paste your [DecimalAI key]({DOCS}/run-it-in-your-code) and `{key}` when prompted. "
            "If you renamed your Part 1 copy, set `AGENT_NAME` to match.",
        ),
        code(
            "connect",
            f'''import os
from getpass import getpass


def api_key(name):
    value = os.environ.get(name, "").strip()
    if value:
        return value

    try:
        from google.colab import userdata
    except ImportError:
        userdata = None
    if userdata is not None:
        try:
            value = (userdata.get(name) or "").strip()
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError, userdata.TimeoutException):
            pass

    value = value or getpass(f"Paste {{name}}: ").strip()
    if not value:
        raise ValueError(f"{{name}} is required. Paste it when prompted or set a Colab Secret.")
    return value


for name in ("DECIMAL_API_KEY", "{key}"):
    os.environ[name] = api_key(name)

AGENT_NAME = "order-support"''',
        ),
        markdown(
            "sample-tool-text",
            "## Sample order data\n\n"
            "`lookup_order` supplies the built-in $49 order. The DecimalAI skill supplies the return policy.",
        ),
        code("sample-tool", LOOKUP_ORDER),
        markdown("agent-text", f"## Connect your agent to DecimalAI\n\n{reuse}"),
        code("agent", framework["agent"]),
        markdown("ask-text", "## Ask a question"),
        code(
            "ask",
            f"QUESTION = {QUESTION!r}\n\n"
            f"async def ask(question):\n{indent(framework['ask'], '    ')}\n\n"
            "\nbefore = await ask(QUESTION)\nprint(before)",
        ),
    ]
    if recorded:
        cells.append(markdown("recorded-reply", RECORDED_REPLY))
    cells.extend([
        markdown(
            "part-4",
            "## Part 4 · See what it did\n\n"
            "### Open your traces\n\n"
            "Run this cell, open the latest kettle run in your Part 1 workspace, and check "
            f"**Recorded skills → Loaded**. [Part 4 walkthrough]({DOCS}/see-what-it-did)",
        ),
        code("open-traces", OPEN_TRACES),
        markdown(
            "rerun-text",
            "### Rerun after saving\n\n"
            "In your agent’s **Overview → Skills**, open `acme-returns-policy`. Click **Edit**, "
            "set the **Opened and working** fee to **5%**, and click **Save**. "
            "Check `FEE_SAVED` and run this cell to compare your replies.",
        ),
        code("rerun", RERUN),
        *evaluation_cells(framework),
    ])
    return {"cells": cells, "metadata": META, "nbformat": 4, "nbformat_minor": 5}


def main():
    examples = {
        "order_support.ipynb": OPENAI_AGENTS,
        "order_support_openai_agents.ipynb": OPENAI_AGENTS,
        **{f"order_support_{key}.ipynb": framework for key, framework in FRAMEWORKS.items()},
    }
    for filename, framework in examples.items():
        nb = notebook(filename, framework, recorded=framework is OPENAI_AGENTS)
        (HERE / filename).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {filename}")


if __name__ == "__main__":
    main()
