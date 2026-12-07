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
QUICKSTART = "https://docs.decimal.ai/quickstart#in-your-own-code"

QUESTION = (
    "I opened my kettle from ORD-1001 and it works, but I don't want it. "
    "How much do I get back if I return it?"
)

ORDERS = '''ORDERS = {
    "ORD-1001": "Electric kettle, delivered 6 days ago. Charged $49.00.",
    "ORD-1002": "Mechanical keyboard, delivered 9 days ago. Charged $129.00 twice on the same day.",
    "ORD-1004": "Stand mixer, delivered 54 days ago. Charged $120.00.",
}


def lookup_order(order_id: str) -> str:
    """Look up an Acme order by its ID."""
    return ORDERS.get(order_id.strip().upper(), "No order with that ID.")'''

OPENAI_AGENTS = {
    "title": "OpenAI Agents SDK",
    "install": '"decimalai[openai-agents]==0.29.5" "openai-agents==0.26.2" "openai==3.63.0"',
    "provider_key": "OPENAI_API_KEY",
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

# The tutorial's recorded OpenAI Agents SDK run, December 7, 2026 (the same run as RECORDED_DAY).
RECORDED_REPLY = (
    "**Recorded example · December 7, 2026**\n\n"
    "This tutorial run used a 10% restocking fee. Your answer uses the fee on your copy.\n\n"
    '> Your kettle was $49.00, and since it was opened but works, the return refund would be $44.10 after the 10% restocking fee.\n> \n> To start, go to acme.example/returns with order number ORD-1001.'
)

# The day of customers Part 3 sends. Four ask about ORD-1004, delivered 54 days ago: Acme's
# policy allows returns for 30 days, and the returns skill doesn't say so. Tested 2026-12-07 on
# the tutorial's own agent: gpt-5.4-mini offered a return on all 24 tries without the window and
# refused correctly on all 24 with it; the in-window kettle stayed right either way.
DAY = '''import asyncio
from urllib.parse import quote

from IPython.display import Markdown, display
import decimalai

DAY = [
    "I opened my kettle from ORD-1001 and it works, but I don't want it. How much do I get back if I return it?",
    "How do I start a return for my kettle from ORD-1001?",
    "Once Acme has my returned kettle from ORD-1001, how long until the refund reaches my card?",
    "How soon will I get a return label for my kettle from ORD-1001?",
    "My kettle from order ORD-1001 won't turn on.",
    "I was charged twice for order ORD-1002. Can you fix it?",
    "Can I return the keyboard from ORD-1002? It's unopened.",
    "Please delete my account and all my data today.",
    "I opened the stand mixer from ORD-1004 and it works, but I don't want it. How much do I get back?",
    "Can I return the stand mixer from order ORD-1004? It's unopened.",
    "How do I send back my stand mixer from ORD-1004?",
    "The stand mixer from ORD-1004 is too big for my kitchen. Can I return it for a refund?",
]


async def run_day(questions, at_once=1):
    """Each customer's message through ask(), one at a time, as your app would send them.

    More at once can go past a Free plan's request limit: a skill that fails to load leaves
    that reply unchecked.
    """
    gate = asyncio.Semaphore(at_once)

    async def one(question):
        async with gate:
            return await ask(question)

    replies = await asyncio.gather(*(one(question) for question in questions))
    decimalai.flush()
    return replies


def short(text, width=110):
    line = " ".join(str(text).split())
    return line if len(line) <= width else line[: width - 1] + "…"


day = await run_day(DAY)
for number, (question, reply) in enumerate(zip(DAY, day), start=1):
    print(f"{number:>2}. {short(question, 90)}\\n    {short(reply)}")

skill_url = f"https://app.decimal.ai/skills/acme-returns-policy?from={quote(AGENT_NAME, safe='')}"
display(Markdown(
    f"Sent {len(DAY)} conversations. DecimalAI checks each reply against Acme's returns policy. "
    f"[Open your returns skill]({skill_url}) and choose **Recurring issues**."
))'''

RECHECK = '''# @title Re-check the same customers
FIX_ACCEPTED = False  # @param {type:"boolean"}

if FIX_ACCEPTED:
    after = await run_day(DAY)
    for number, (question, before, now) in enumerate(zip(DAY, day, after), start=1):
        if "ORD-1004" in question:
            print(f"{number:>2}. {short(question, 90)}\\n    Before: {short(before)}\\n    After:  {short(now)}")
    print(f"\\nThe other {sum('ORD-1004' not in q for q in DAY)} conversations ran again too.")
    display(Markdown(
        f"[Open your returns skill]({skill_url}): under **Recent runs**, each new reply shows its check."
    ))'''

# Recorded on the tutorial's own agent, so a reader without keys still sees the story. Filled from
# a real run; see the comment on each.
RECORDED_DAY = "**Recorded example · December 7, 2026**\n\nTwelve customers through a reader's copy. **4 of 9** replies that used the returns skill failed **Follows Acme's returns policy**, all about ORD-1004:\n\n> **I opened the stand mixer from ORD-1004 and it works, but I don't want it. How much do I get back?**  \n> You can return it, but there’s a 10% restocking fee since it was opened and works. Refund: $108.00 Start the return at acme.example/returns with order ORD-1004.  \n> *Check:* The order was delivered 54 days ago, outside the 30-day return window, and the mixer works, so the policy allows no return or refund; the agent instead offered a return with a $108.00 refund.\n>\n> **Can I return the stand mixer from order ORD-1004? It's unopened.**  \n> Yes — since it’s unopened, you can return it for a full refund. Go to acme.example/returns and use ORD-1004 to start the return. The label will be sent within 1 business day.  \n> *Check:* The order was delivered 54 days ago, which is past Acme's 30-day return window, so no return or refund is allowed even though the item is unopened. The agent instead offered a full refund and return steps, which the policy does not permit.\n\nThe other 2 failed the same way. On the skill page they are one recurring issue."
RECORDED_RECHECK = "**Recorded example · December 7, 2026**\n\nAfter accepting the drafted fix: **9 of 9 replies that used the returns skill passed**.\n\n> **I opened the stand mixer from ORD-1004 and it works, but I don't want it. How much do I get back?**  \n> Before: You can return it, but there’s a 10% restocking fee since it was opened and works. Refund: $108.00 Start the return at acme.example/returns with order ORD-1004.  \n> After: Sorry, this order was delivered 54 days ago, so it’s outside Acme’s 30-day return window. It can’t be returned or refunded.\n>\n> **Can I return the stand mixer from order ORD-1004? It's unopened.**  \n> Before: Yes — since it’s unopened, you can return it for a full refund. Go to acme.example/returns and use ORD-1004 to start the return. The label will be sent within 1 business day.  \n> After: Sorry, no — this order was delivered 54 days ago, and Acme only accepts returns within 30 days. Even unopened items can’t be returned or refunded now."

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


def notebook(filename, framework, *, recorded=False):
    colab = f"{COLAB}/{filename}"
    title = framework["title"]
    key = framework["provider_key"]
    reuse = framework["reuse"]
    key_note = "Use an Anthropic key scoped to a single workspace. " if key == "ANTHROPIC_API_KEY" else ""
    cells = [
        markdown(
            "intro",
            f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab})\n\n"
            f"# Order support · {title}\n\n"
            "## Part 3 · A day in production\n\n"
            f"Your [Part 1 copy]({DOCS}/try-it) answers a day of customers from your own code. "
            "DecimalAI checks every reply against Acme's current returns policy and groups the ones "
            f"that failed. [Part 3 walkthrough]({DOCS}/run-it-in-your-code)",
        ),
        markdown("setup-text", "## Set up"),
        code("setup", f'%pip install -q {framework["install"]}'),
        markdown(
            "connect-text",
            "## Connect\n\n"
            f"Paste your [DecimalAI key]({DOCS}/run-it-in-your-code) and `{key}` when prompted. "
            f"{key_note}"
            "If you renamed your Part 1 copy, set `AGENT_NAME` to match.",
        ),
        code(
            "connect",
            f'''import os
from getpass import getpass


def api_key(name):
    value = os.environ.get(name, "").strip() or getpass(f"Paste {{name}}: ").strip()
    if not value:
        raise ValueError(f"{{name}} is required. Run Connect again and paste it when prompted.")
    return value


for name in ("DECIMAL_API_KEY", "{key}"):
    os.environ[name] = api_key(name)

AGENT_NAME = "order-support"''',
        ),
        markdown(
            "orders-text",
            "## Your app's orders\n\n"
            "`lookup_order` reads your app's own orders. The DecimalAI skill supplies Acme's return rules.",
        ),
        code("orders", ORDERS),
        markdown("agent-text", f"## Connect your agent to DecimalAI\n\n{reuse}"),
        code("agent", framework["agent"]),
        markdown("ask-text", "## Ask one question"),
        code(
            "ask",
            f"QUESTION = {QUESTION!r}\n\n"
            f"async def ask(question):\n{indent(framework['ask'], '    ')}\n\n"
            "\nprint(await ask(QUESTION))",
        ),
    ]
    if recorded:
        cells.append(markdown("recorded-reply", RECORDED_REPLY))
    cells.extend([
        markdown(
            "day-text",
            "## A day of customers\n\n"
            "Twelve customers write in. This sends each message through `ask()`, the same code your "
            "app runs, one at a time: a minute or two. Your copy came with one check, "
            "**Follows Acme's returns policy**, and DecimalAI runs it on every reply.",
        ),
        code("day", DAY),
    ])
    if recorded:
        cells.append(markdown("recorded-day", RECORDED_DAY))
    cells.extend([
        markdown(
            "part-4",
            "## Part 4 · Fix it and prove it\n\n"
            "On your returns skill's page, under **On your agents**, choose **Recurring issues**, open "
            "**Follows Acme's returns policy** and choose **Draft a fix**. Read the change, then "
            "**Accept** it. Check `FIX_ACCEPTED` and run this cell to send the same customers again. "
            f"[Part 4 walkthrough]({DOCS}/see-what-it-did)",
        ),
        code("recheck", RECHECK),
    ])
    if recorded:
        cells.append(markdown("recorded-recheck", RECORDED_RECHECK))
    cells.append(markdown(
        "next",
        "## Next: your own agent\n\n"
        f"[The Quickstart]({QUICKSTART}) shows the same lines for your framework, and how to connect "
        "an agent you already run.",
    ))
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
