# DecimalAI Python SDK

**A registry of agent skills with test results. See what a skill changes, then add it to the agent you already have.** The open source SDK for [DecimalAI](https://decimal.ai). Your agent's prompt and skills live outside your framework code, so moving it between LangChain, OpenAI Agents, the Claude Agent SDK, Pydantic AI, Google ADK and the plain OpenAI, Anthropic and Gemini SDKs keeps both.

[![PyPI](https://img.shields.io/pypi/v/decimalai)](https://pypi.org/project/decimalai/)
[![Downloads](https://static.pepy.tech/badge/decimalai/month)](https://pepy.tech/project/decimalai)
[![CI](https://img.shields.io/github/actions/workflow/status/decimal-labs/decimalai-python/ci.yml?branch=main)](https://github.com/decimal-labs/decimalai-python/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/decimalai)](https://pypi.org/project/decimalai/)
[![License: MIT](https://img.shields.io/pypi/l/decimalai)](https://github.com/decimal-labs/decimalai-python/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/support-agent/support_agent.ipynb)

[Docs](https://docs.decimal.ai) · [Registry](https://app.decimal.ai/skills) · [Leaderboard](https://app.decimal.ai/skills/leaderboard) · [Changelog](https://docs.decimal.ai/changelog)

## Add a skill in three steps

No DecimalAI account needed. A skill is a `SKILL.md` file: instructions your agent reads when a task calls for them.

**1. Find a skill.** Each result says how an agent did with the skill and without it.

```text
$ pip install "decimalai[openai-agents]"
$ decimalai skills search playwright-cli

  playwright-cli, by microsoft
    Automate browser interactions, test web pages and work with Playwright tests.
    Passed 23 of 23 test cases with the skill, and 7 of 23 without it. Safety review: passed.
    decimalai skills add playwright-cli
```

**2. Add it to your project.** It goes in `.agents/skills/playwright-cli/`, and the exact bytes are locked so CI gets the same ones. Cursor, Copilot, Cline, Warp and Codex read that folder by themselves; start a new chat. For Claude Code, the command prints the line to run.

```bash
decimalai skills add playwright-cli
```

**3. Run your agent with it.** `agent_config()` gives your agent the skills on the project's list, and a `load_skill` tool to read one when a task calls for it.

```python
from agents import Agent, Runner
from decimalai.openai_agents import agent_config

support = agent_config("my-agent", fallback="You are a helpful assistant.")
agent = Agent(name=support.name, instructions=support.instructions, tools=[*support.tools])

question = "What command connects the browser CLI tool to a browser already running on http://localhost:9222?"
print(Runner.run_sync(agent, question).final_output)
```

Set `OPENAI_API_KEY` and run it. Without the skill, a model guesses a command that doesn't exist. LangChain, Pydantic AI, Google ADK, the Claude Agent SDK, and the OpenAI, Anthropic and Gemini SDKs have the same `agent_config()`: see [Quick Start](https://github.com/decimal-labs/decimalai-python#quick-start), or the [Quickstart](https://docs.decimal.ai/quickstart) for Claude Code, Cursor and each framework step by step.

When a run in your terminal opens a skill, a last line says so: `my-agent used playwright-cli v6`. With an API key, it links to the run. `DECIMALAI_RUN_LINE=0` turns it off.

### What an account adds

| You have | You can |
|---|---|
| No account | Find skills, read their test results, add them to your project, run your agent |
| Free account | Change the prompt and skills without redeploying, see which skills each run used, test with and without a skill, publish your own skills |
| Paid plan | More usage, more seats, skill analytics, longer history |

Other commands that need no key:

- `decimalai skills pull <slug>` copies any published skill's folder (SKILL.md and its bundled files) to disk: a loose copy that nothing updates.
- `decimalai starter support --project ./support-agent` downloads a frozen, runnable Support project. Its Python standard-library runtime uses your OpenAI key locally and uploads no traces; `python3 agent.py --check-setup` verifies the files and `--checks` makes two task and two judge calls. The [public builder](https://app.decimal.ai/skills/packs/support/build) downloads the same project without installing the SDK.
- The [`agentversion`](https://pypi.org/project/agentversion/) manifest flow ([below](https://github.com/decimal-labs/decimalai-python#open-standard-agentversion)) diffs and gates agent manifests fully locally.

## Installation

```bash
pip install decimalai
```

With uv: `uv pip install decimalai`.

Requires **Python 3.10+** (`pip` won't install current releases on older Pythons). The `[adk]`, `[pydantic-ai]` and `[all]` extras need **Python 3.11+**: the google-adk and pydantic-ai-slim releases they install require it. On Python 3.10 pip does not refuse them; it installs an older decimalai instead (see [below](https://github.com/decimal-labs/decimalai-python#when-pip-installs-an-older-decimalai)).

`[langchain]` installs on Python 3.10 with one limit there. asyncio on 3.10 cannot hand a run's config to an async LangGraph node, so a model that the node calls without passing `config` on, as `create_agent`'s model node does, runs outside the run. Under `ainvoke` / `astream` the run's trace leaves those model calls out (a handler installed by `init(langchain=True)` traces each one apart from the run); the agent's prompt and skills still reach the model. The SDK logs a warning the first time it happens. Sync `.invoke()` runs and every run on Python 3.11+ are unaffected.

Each framework extra supports the framework's latest release only, and floors it there.

The core install is deliberately thin (tracing, CLI, manifests, skills). Framework and provider adapters ship as extras — install the one matching your stack:

| Your agent uses | Install |
|---|---|
| LangChain | `pip install "decimalai[langchain]"` |
| LangGraph | `pip install "decimalai[langchain,langgraph]"` |
| OpenAI Agents SDK | `pip install "decimalai[openai-agents]"` |
| OpenAI SDK: your own Chat Completions / Responses loop | `pip install "decimalai[openai]"` |
| Gemini API (google-genai): your own Gemini calls | `pip install "decimalai[google-genai]"` |
| Anthropic Messages API | `pip install "decimalai[anthropic]"` |
| Several of these: every framework adapter (not `[evals]`, see below) | `pip install "decimalai[all]"` |

Available extras: `[langchain]`, `[langgraph]`, `[openai]`, `[openai-agents]`, `[anthropic]`, `[google-genai]`, `[llamaindex]`, `[claude-agent-sdk]`, `[pydantic-ai]`, `[adk]`, `[evals]`, `[all]`.

`[evals]` installs litellm, which pins `openai<3`, while `[openai]`, `[openai-agents]` and `[pydantic-ai]` need `openai>=3`. So `[evals]` is not part of `[all]`, and it cannot be installed in the same environment as those three. CrewAI has no extra for the same reason: install `crewai` yourself, beside the adapters that run on `openai<3`.

### When pip installs an older decimalai

Extras that cannot be installed together are not an error to pip. It goes back through older decimalai releases until one resolves, installs that, and prints nothing (`uv pip install` does the same). Two requests do this today, and both end on **decimalai 0.13.9**, the last release before the framework floors above, without this release's fixes:

- `[evals]` together with `[openai]`, `[openai-agents]`, `[pydantic-ai]` or `[all]`, on any Python.
- `[adk]`, `[pydantic-ai]` or `[all]` on Python 3.10.

Check the version you got. `Version: 0.13.9` means pip fell back:

```bash
pip show decimalai
```

Put a floor on decimalai itself, and pip names the conflict and stops instead of installing 0.13.9:

```bash
pip install "decimalai[adk]>=0.14"
```

## Quick Start

### LangChain / LangGraph

```python
from langchain.agents import create_agent
from decimalai.langchain import agent_config

# The agent's prompt and skills from DecimalAI, as one middleware: every model call gets
# the saved prompt, then the agent's skill list, and the load_skill tool. Its runs are traced.
support = agent_config("support")
agent = create_agent("openai:gpt-5.4-mini", tools=[lookup_order], middleware=[support.middleware])
agent.invoke({"messages": [{"role": "user", "content": "Where is my order?"}]})
```

A conversation (a `thread_id`, with a checkpointer) keeps its first message's system message and
`load_skill` definition, so a prompt saved mid-chat cannot break it: Claude rejects a changed one
once a thinking block is in the history. `{{variables}}` in the saved prompt are filled from the
run's `context=`. To trace every LangChain call in the process with no skills,
`decimalai.init(langchain=True)`.

A trace is sent when a **chain, agent, or graph run completes**. A bare `llm.invoke("Hello!")`
with no surrounding chain never reaches that boundary, so it sends nothing — wrap the call, or
see [manual tracing](https://docs.decimal.ai/sdk/python/frameworks/langchain) for the per-call
handler.

### OpenAI Agents SDK

```python
from agents import Agent, Runner
from decimalai.openai_agents import agent_config

support = agent_config("support", fallback=BASE_INSTRUCTIONS)   # reads DECIMAL_API_KEY

agent = Agent(
    name=support.name,
    instructions=support.instructions,    # the agent's saved prompt, then its skill list
    tools=[lookup_order, *support.tools], # + load_skill
)
result = Runner.run_sync(agent, "Where is ORD-1001?")
```

`agent_config()` reads the agent's prompt and keeps a local copy, re-read in the background, so a
prompt saved in the dashboard reaches the next run (within a minute) with no redeploy. Each run's
skill list is routed on that run's own message: the first run before its model call, later runs from
a local copy while their decision is recorded in the background, and an agent with more skills than
its skill list holds before every model call. Prompt variables (`{{name}}`) are filled from
`Runner.run(..., context=...)`; a missing value stops the run before the model call. Nothing in the
OpenAI SDK is patched and other agents in the process are untouched. Each run is traced with its
prompt version and the skills offered, loaded and delivered. `init(openai_agents=True)` (or
`instrument()`) traces runs and changes no agent; skills come only from `agent_config()`.

On Claude (through LiteLLM), give a chat's runs one `RunConfig(group_id=...)`, its thread id: they
keep the first run's instructions and `load_skill` definition, because Claude rejects a turn whose
instructions or tools changed since a thinking block in its history was made (HTTP 400); a newer
saved prompt reaches the next chat. `support.conversation(group_id, state=...)` and `chat.state`
carry a chat to another process.

### Pydantic AI

```python
from pydantic_ai import Agent
from decimalai.pydantic_ai import agent_config

support = agent_config("support", fallback=BASE_INSTRUCTIONS)   # reads DECIMAL_API_KEY

agent = Agent(
    "openai:gpt-5.4-mini",
    name=support.name,
    tools=[lookup_order],
    capabilities=[support],   # the agent's saved prompt, its skill list, and load_skill
)
result = agent.run_sync("Where is ORD-1001?", deps=customer)
```

`support` is a Pydantic AI capability: its instructions are the saved prompt (its `{{variables}}`
filled from the run's `deps`), then the skill list routed on the run's prompt, and its toolset is
`load_skill`. Each run is one trace filed under the DecimalAI agent, with no other line:
`agent_config()` puts DecimalAI's OpenTelemetry exporter on the global tracer provider, sending only
its runs, and instruments each run of the capability with Pydantic AI's own spans (its model and tool
calls, any provider); other agents in the process are not instrumented. A run the app already
instruments (`Agent.instrument_all()`, Logfire) keeps that instrumentation, and one whose model's SDK
`decimalai.init(openai=True)` traces is not instrumented twice. Nothing in Pydantic AI is patched.

### Google ADK

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from decimalai.adk import DecimalAIPlugin, agent_config

support = agent_config("support", fallback=BASE_INSTRUCTION)   # reads DECIMAL_API_KEY

agent = LlmAgent(
    name="support_agent",                  # ADK's own name, a Python identifier
    model="gemini-3.5-flash",
    instruction=support.instruction,       # the agent's saved prompt, then its skill list
    tools=[lookup_order, *support.tools],  # + load_skill
)
app = App(name="support_app", root_agent=agent, plugins=[DecimalAIPlugin()])
runner = InMemoryRunner(app=app)
```

`support.instruction` is an ADK instruction provider: ADK calls it before each model request, and
each invocation's skill list is routed once, on that invocation's message. Prompt variables
(`{{name}}`) are filled from the session's state (ADK fills no `{var}` of its own in a provider's text); a missing
value stops the run before the model call. `DecimalAIPlugin()` in the `App` makes each invocation one
trace, filed under the DecimalAI agent with its prompt version and the skills offered, loaded and
delivered; a runner built without it is not traced. Nothing in ADK is patched. An agent that carries
ADK's own `SkillToolset` gets no DecimalAI skills.

### OpenAI SDK (Chat Completions and Responses API)

```python
from openai import OpenAI
from decimalai.openai import agent_config

client = OpenAI()
support = agent_config("support", fallback=BASE_PROMPT)   # reads DECIMAL_API_KEY

with support.run(question, variables=customer) as run:
    messages = [{"role": "system", "content": run.system}, run.message]
    while True:
        reply = client.chat.completions.create(
            model="gpt-5.4-mini", messages=messages,
            tools=[*my_tools, *run.tools],          # + load_skill
        ).choices[0].message
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            messages.append(run.tool_result(call) or my_tool_result(call))
answer = reply.content
```

The same shape as the Anthropic module below: one run is one user message, opening it routes the
skill list on that message, fills the prompt's variables (`{{name}}`) from `variables=` and starts the
run's trace, and closing it sends the trace, filed under the DecimalAI agent with its prompt version
and the skills offered and loaded. `run.system` is the system message's text, `run.message` the user
turn, `run.tools` the `load_skill` tool in Chat Completions' shape, and `run.tool_result(call)`
answers a `load_skill` call with its `tool` message (`None` for your own tools). On the Responses
API pass `instructions=run.system`, `input=[run.message]` and `tools=[*my_tools, *run.response_tools]`;
`run.tool_result(call)` answers a `function_call` item with its `function_call_output`. Send
`instructions` with every request: a `previous_response_id` does not carry them over. The tools are
plain dicts and calls are read as the SDK returns them or as dicts, so an OpenAI-compatible endpoint
or LiteLLM's `completion()` takes the same run; only calls made through an `openai` client are traced.
`async with` and `await run.atool_result(call)` serve `AsyncOpenAI`, and `support.conversation()` keeps
a chat's system text and tool fixed, as on Anthropic. `agent_config()` turns on OpenAI tracing
(OpenInference's instrumentor, installed by `decimalai[openai]`) for its runs only;
`init(openai=True)` traces every OpenAI call.

### Gemini API (`google-genai`)

```python
from google import genai
from google.genai import types
from decimalai.google_genai import agent_config

client = genai.Client()
support = agent_config("support", fallback=BASE_PROMPT)   # reads DECIMAL_API_KEY

with support.run(question, variables=customer) as run:
    chat = client.chats.create(model="gemini-3.5-flash", config=types.GenerateContentConfig(
        system_instruction=run.system,          # the agent's saved prompt, then its skill list
        tools=[lookup_order, *run.tools],       # your functions, then load_skill
    ))
    answer = chat.send_message(run.message).text
```

The same run as the OpenAI and Anthropic modules: one trace per user message, filed under the
DecimalAI agent. `run.tools` is `load_skill` as a Python function for the SDK's automatic
function calling; a loop of your own takes `run.tool_params` (a function declaration) and answers
each of `response.function_calls` with `run.tool_result(call)` (`None` for your own functions).
Automatic function calling raises `KeyError` when the model asks for a function you did not pass,
so `decimalai init --framework google-genai` writes the loop instead. `agent_config()` turns on
Gemini tracing (`decimalai[google-genai]` installs the instrumentor) for its runs only;
`init(google=True)` traces every Gemini call.

### Anthropic Messages API

```python
import anthropic
from decimalai.anthropic import agent_config

client = anthropic.Anthropic()
support = agent_config("support", fallback=BASE_SYSTEM)   # reads DECIMAL_API_KEY

question = "Where is ORD-1001?"
with support.run(question, variables=customer) as run:
    runner = client.beta.messages.tool_runner(
        model="claude-haiku-5-5",
        max_tokens=4096,
        system=run.system,                  # the agent's saved prompt, then its skill list
        tools=[lookup_order, *run.tools],   # + load_skill
        messages=[{"role": "user", "content": question}],
    )
    answer = runner.until_done()
```

One run is one user message, from the question to the final answer. Opening it routes the skill
list on that message, fills the prompt's variables (`{{name}}`) from `variables=` (a missing value stops the run before
any model call) and starts the run's trace; closing it sends the trace, filed under the DecimalAI
agent with its prompt version and the skills offered and loaded. `support.run()` calls no model:
make the model calls inside the `with` block, and consume a Tool Runner there, since it sends nothing
until it is iterated. A hand-written `client.messages.create()` loop takes `run.tool_params` (the same tool as a plain
definition) and answers each `tool_use` block with `run.tool_result(block)`, which returns `None`
for your own tools. `async with support.run(...)` gives async tools for `AsyncAnthropic`'s Tool Runner.

A chat keeps one conversation, and a conversation's `system` and tools stay byte for byte what its
first message got. Anthropic rejects a request whose system prompt or tool definitions changed once a
thinking block is in the history (HTTP 400), so a prompt saved or a skill assigned later reaches the
next conversation, and per-message facts belong in the user message. The user turn comes from the
run too: `run.message` is the question, plus, for an agent whose skill list is cut to fit, the
skills routed for this message that the chat has not shown yet:

```python
chat = support.conversation(variables=customer)   # one per chat
history = []                                    # the chat's messages, kept with it

with chat.run(question) as run:
    history.append(run.message)                 # the question (+ skills new to this chat)
    runner = client.beta.messages.tool_runner(
        model="claude-haiku-5-5", max_tokens=4096,
        system=run.system, tools=[lookup_order, *run.tools], messages=list(history),
    )
    for message in runner:                      # until_done() returns only the last message
        history.append({"role": "assistant", "content": message.content})
        if reply := runner.generate_tool_call_response():
            history.append(reply)
saved = chat.state                              # JSON: support.conversation(state=saved) resumes it
```

A server that keeps no chat in memory stores `chat.state` beside the history. Nothing in the
Anthropic SDK is patched, and other clients get no skills. `agent_config()` turns on Anthropic tracing
(OpenInference's instrumentor, installed by `decimalai[anthropic]`) on the same pipeline as
`init(anthropic=True)` and sends only its runs, not other Claude calls or the app's own spans;
`init(anthropic=True)` traces every call and changes no request. Set up tracing before the first
`agent_config()`: your own OpenTelemetry tracer provider, and `decimalai.init(otel=True)` or
`init(crewai=True)`.

### Your own model calls

For code that calls a model itself (a provider SDK, your own tool loop), the top-level
`decimalai.agent_config()` hands over the same prompt and skills as plain values:

```python
import decimalai

support = decimalai.agent_config("support", fallback=BASE_PROMPT)

run = support.run(question, variables=customer)  # one user message
system = run.system                              # the prompt, filled, then this run's skill list
tools = [*my_tools, run.tool_spec]               # load_skill as {name, description, parameters}
# ...and when the model calls load_skill:
text = run.load_skill(tool_input["name"])
```

Each `support.run()` is one run, routed on its message the way an OpenAI Agents run is, with the
prompt's variables (`{{name}}`) filled from `variables=`. A run serves its own `load_skill` calls,
from any thread. `support.prompt` is the saved prompt as written, for code that wants only the text. On the OpenAI SDK
use `decimalai.openai.agent_config()` ([above](#openai-sdk-chat-completions-and-responses-api)), which hands
the tool over in OpenAI's shapes and traces each run with no other setup; on the Anthropic Messages
API use `decimalai.anthropic.agent_config()` ([above](#anthropic-messages-api)): Anthropic reads a
tool's schema from `input_schema`, and `tool_spec` gives it as `parameters`.

`init(crewai=True)` installs the same thing as `decimalai.crewai.instrument(agent_name=..., enable_skill_loader=True)`. Use one or the other, not both. `init(langchain=True)` traces only.

### Any Framework — Manual Tracing

```python
import decimalai

decimalai.init()

@decimalai.trace(agent_name="my-agent")
def run_agent(query):
    msgs = [{"role": "user", "content": query}]
    resp = openai.chat.completions.create(model="gpt-4o", messages=msgs)
    decimalai.log_llm_call(
        model="gpt-4o",
        input=msgs,
        output={"content": resp.choices[0].message.content},
    )
    return resp.choices[0].message.content
```

### Environment Variable Setup (No Code Changes)

Set two variables and run your app. Tracing starts when `decimalai` is imported:

```bash
export DECIMAL_API_KEY=dai_sk_...
export DECIMAL_AUTO_TRACE=langchain
python app.py
```

`DECIMAL_AUTO_TRACE=<framework>` (`langchain`, `openai-agents`, `crewai`, `llamaindex`, ...) runs the matching `decimalai.init()` framework flag at import. On `crewai` that includes the skill loader: each task's description goes to the platform's router, and a skills menu (plus a skill body) is added to the prompt. `langchain` and `openai-agents` trace only; an agent gets its skills from its framework's `agent_config()`. Google ADK has no flag: put `DecimalAIPlugin()` in your `App` ([above](#google-adk)). `DECIMALAI_SKILLS=0` (or `false`/`no`/`off`) keeps it to tracing; it is the default of `init(skills=...)`, so it applies to the flags in code too, and an explicit `skills=` argument wins over it.

## Skills

DecimalAI auto-discovers your existing [SKILL.md](https://agentskills.io) files and provides observability — tracking which skills activate, how effective they are, and how they change over time.

### Auto-Discovery (Bring Your Own Skills)

If you already have SKILL.md files (from `npx skills add`, your team's repo, or hand-written), the SDK discovers them automatically:

```python
import decimalai
decimalai.init(api_key="dai_sk_...", agent_name="support-agent")

from decimalai.openai_agents import instrument
instrument(disk_sync=True)  # Scans .claude/skills/, .agents/skills/, etc. → syncs the ones you wrote onto support-agent
```

A new skill reaches only the agents you add it to, so name the agent: `decimalai skills sync --to-agent support-agent` does the same from the command line, and a sync that names none leaves the skills it creates on no agent.

Supports 32 agent runtimes: Claude Code, Cursor, Copilot, Windsurf, Continue, and more.

### Registry Search, Use & Fork

Find community skills, and link the ones you want into your workspace:

```python
from decimalai.skill_router import SkillRouter
router = SkillRouter(api_key="dai_sk_...")

# Search the public registry
results = router.search("code review security")

# Link a skill into your workspace (no copy): your agents are offered it, and it tracks the author's updates
router.use("playwright-cli")

# Take an editable copy, only if you intend to change it: it replaces the original on the agents
# that had it, and reaches others when you add it to them (offer_scope="workspace": every agent)
router.fork("playwright-cli")
```

### Skills on Disk

For a runtime that loads SKILL.md folders itself, install registry skills into the project, like packages:

```bash
decimalai skills add playwright-cli
```

| Command | What it does |
|---|---|
| `decimalai skills add playwright-cli` | Records it in `.decimal/skills.toml`, writes `.agents/skills/<name>/` and locks its bytes |
| `decimalai skills install --frozen` | For CI and Docker: installs exactly what `.decimal/skills.lock` records, or refuses |
| `decimalai skills update` | Moves `latest` entries to the newest version |
| `decimalai skills status` | Compares the installed folders with the lock, and `./skills` with the platform |
| `decimalai skills verify` | Names what a native skill loader would reject |
| `decimalai skills remove playwright-cli` | Takes the skill out of the project |
| `decimalai skills scan ./skills` | Local, deterministic safety scan (free, offline) |
| `decimalai skills review my-skill` | Safety review by a model, on DecimalAI: the skill's intent and content |
| `decimalai skills benchmark ./my-skill` | Runs the skill's tests with and without it, on DecimalAI (metered) |
| `decimalai skills push results.json` | Uploads the output of a local `skillevaluation run` (unverified) |

Commit `.decimal/skills.toml` and `.decimal/skills.lock`. A folder you edited by hand is never replaced without `--force`, which backs it up first. Without an API key, `add`, `install` and `update` work anonymously for public skills. Each of these commands exits with a code listed in `decimalai skills --help`, and the same engine is `from decimalai import skillpkg` in Python; `router.status()` and `router.update_skills()` run `skills status` and `skills update` for the project.

Point the framework's own skill loader at the installed skills with its helper, and DecimalAI records every skill the loader hands the model as an activation carrying the exact version the model received (native mode, 0.16):

```python
import decimalai
from claude_agent_sdk import ClaudeAgentOptions
from decimalai.claude_agent_sdk import skills_plugin

decimalai.init(claude_agent_sdk=True)
# .agents is a Claude Code plugin, decimalai-skills, holding the installed skills
options = ClaudeAgentOptions(plugins=[skills_plugin()])
```

The other seven have one too: `decimalai.adk.skills()`, `decimalai.crewai.skills()` (plus `skill_tools()`, the resource reader and script runner CrewAI lacks), `decimalai.openai_agents.sandbox_skills()`, `decimalai.deepagents.skills()`, `decimalai.agent_framework.skills()`, `decimalai.pydantic_ai_harness.skills()` and `decimalai.strands.skills()`; import the module first. The skill router stays out of an agent whose own loader serves its skills. Each framework's setup, and which loaders keep serving the old version after `decimalai skills update`, is in [Native Skill Loaders](https://docs.decimal.ai/guides/native-skill-loaders). From the Claude Code CLI: `claude --plugin-dir "$(git rev-parse --show-toplevel)/.agents"`. `decimalai.skills_dir()` (or `skills_dir(relative_to=...)`) gives the folder itself.

No adapter writes skills to disk on its own: `decimalai skills add` (or `router.export(name)`) is the one way a registry skill gets there. A project whose `.decimal/skills.lock` decimalai 0.14 wrote is refused until you run `decimalai skills migrate` in it once.

### Skill Delivery at Runtime

Discovery and sync (above) get skills *into the platform*. To get them **into your agent's context at runtime**, LangChain, OpenAI Agents SDK, Pydantic AI, Google ADK and Anthropic Messages API agents use their framework's `agent_config()` ([above](#langchain--langgraph)). CrewAI turns its skill loader on with `init(crewai=True)` or its adapter's `instrument()`:

```python
import decimalai
decimalai.init()

from decimalai.crewai import instrument
instrument(enable_skill_loader=True)
```

On CrewAI (crewai>=1.15.27) the loader rides CrewAI's own `before_llm_call` hook, and `instrument()` also turns on CrewAI tracing — the same exporter `init(crewai=True)` installs, once per process. Call it before the first `kickoff()`, because CrewAI copies its hook list into each agent executor when it builds one:

```python
import decimalai
decimalai.init()

from decimalai.crewai import instrument
instrument(agent_name="support", enable_skill_loader=True)

support = decimalai.agent_config("support")
agent = Agent(role="Support", goal="Resolve the ticket", backstory=support.prompt or "", llm=llm)
Crew(agents=[agent], tasks=[Task(description=question, expected_output="the answer", agent=agent)]).kickoff()
```

Tracing needs the OpenInference CrewAI instrumentor (`pip install openinference-instrumentation-crewai`) plus the one for your model's provider SDK (`openinference-instrumentation-openai`, …), exactly as for `init(crewai=True)`.

Every integration can hand your program each run it records. To score one, keep its `id` there and, after `decimalai.flush()` has sent it, call `decimalai.eval(trace_id=run_id, name="solved", score=1.0)`. On CrewAI, `instrument(..., on_trace=fn)` calls `fn` once per CrewAI run, failed runs included, with a copy of the finished trace (a `RunTrace` with its `id`, `parent_trace_id`, routing id and delivered skills) before it is exported. An `fn` that raises is logged and changes nothing else. A run made inside `decimalai.start_trace()` is filed as that trace's child (`parent_trace_id`), with or without an observer. CrewAI's trace is built from OpenTelemetry spans that wait in a batch queue, so call `decimalai.flush()` before a short-lived process reports or exits: it exports those spans first, waiting at most five seconds, and then sends.

With the loader on, the router adds a ranked **skill list** to the prompt (one short row per skill: name + when to use it). A row alone is only an *offer* — the skill's actual content (its body) reaches the model through one of three delivery mechanisms:

- **Body injection** — `decimalai.init(inject_skill_body=...)` (or `DECIMALAI_INJECT_SKILL_BODY=0/1`) injects the top-routed skill's full body into the prompt. Bodies go in complete or not at all: one that does not fit the per-turn token budget is left out, never trimmed. A body is injected only when the platform says it ranked the result by this turn's message (`query_ranked`), so a "thanks!" gets the skill list alone. A degraded result still counts when it is ranked, such as lexical-only retrieval while embeddings are down. Two bodies go in ranked or not: the `priority_skills` the platform offered, and the agent's only skill when its whole skill list is one skill (which therefore reaches small talk too). The flag is **tri-state, not opt-in**: left unset it defaults **on** for the adapter where injection is the only body channel (`crewai`, which registers no `load_skill` tool) and **off** for agents set up with a framework's `agent_config()` (LangChain, OpenAI Agents, Pydantic AI, Google ADK, Anthropic), which fetch bodies with `load_skill` rather than double-deliver; switching that tool off makes injection take over there too. An explicit `True`/`False` always wins.
- **`load_skill` tool** — an agent set up with a framework's `agent_config()` (LangChain, OpenAI Agents, Pydantic AI, Google ADK, Anthropic) gets a `load_skill` tool beside its skill list, so the model can fetch an offered skill's body mid-run. Each load names the run's routing decision (`routing_id`), and the platform decides what to serve: any skill your org owns, has installed or has assigned to the agent (including one the list's cap left off this run's skill list), and a skill reachable only through the public registry just when the run was offered it, so a prompt injection can't load an arbitrary registry skill by name. The SDK refuses no name itself, apart from an Anthropic run whose whole skill list fits, which answers a name not on it with an error (the Anthropic SDK does not check a tool's input against its schema); a load from a router that has never routed (a hand-built list, a direct `SkillRouter.load_skill()` call) names no decision and is not confined. An agent whose own skill loader serves its skills (an OpenAI `SandboxAgent` with `Skills`, ADK's `SkillToolset`, CrewAI's `skills=`, Deep Agents, the Pydantic AI harness) gets neither the tool nor the skill list. An `agent_config()` agent that has another tool named `load_skill` gets no DecimalAI skills on LangChain, OpenAI Agents and Google ADK (with one warning); Pydantic AI refuses to run it, since two of its tools would share a name. On by default; kill switch: `decimalai.init(load_skill_tool=False)` or `DECIMALAI_LOAD_SKILL_TOOL=0`. It is **not** an `agent_config()` parameter.
- **Always include** — a skill set to "always include" on the agent (its skill's panel on the agent's page in the dashboard, or `SkillRouter.set_always_include(agent, skill)`) goes into every run in full, for a skill nearly every answer needs, like a reply format: after the skill list on most frameworks, so a conversation keeps it with the list, and as one tagged message at a LangChain thread's first message. The run's trace says it was delivered; `load_skill` answers for it that it is already loaded.
- **Native loading from disk** — for runtimes that load SKILL.md folders themselves (Claude Code, Google ADK, ...), install skills with `decimalai skills add` and point the runtime at `decimalai.skills_dir()` (see [Skills on Disk](https://github.com/decimal-labs/decimalai-python#skills-on-disk)), and let the runtime deliver them; each framework's helper also records every load as an activation of the version delivered. No copy is taken and no fork is needed; you can install a skill you only linked.

Delivery support differs per adapter — the asymmetry is structural (`load_skill` needs a tool loop that can send a tool result back):

| Adapter | Skill list + body injection | `load_skill` tool | Notes |
|---|---|---|---|
| `decimalai.openai_agents` | ✅ | ✅ | from `agent_config()`: `instructions` carries the skill list, `tools` the `load_skill` tool; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.pydantic_ai` | ✅ | ✅ | from `agent_config()`, a capability: routed once per run on the run's prompt, every turn of a conversation included; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.langchain` | ✅ | ✅ | from `agent_config()`, a `create_agent` middleware: every model call gets the system message (the saved prompt, then the skill list) and the `load_skill` tool, and a thread keeps its first message's; a later message's new skills arrive as a tagged message; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.adk` | ✅ | ✅ | from `agent_config()`: `instruction` carries the skill list, `tools` the `load_skill` tool; routed once per invocation on its message; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.crewai` | ✅ | ❌ injection-only | inserted after CrewAI's system prompt by a `before_llm_call` hook (crewai>=1.15.27), routed on the task description; `enable_load_skill_tool` accepted but dormant (warns) |
| `decimalai.anthropic` | ✅ | ✅ | from `agent_config()`, one `support.run(message)` per user message: `run.system` carries the skill list, `run.tools` (Tool Runner) or `run.tool_params` (`messages.create`) the `load_skill` tool; routed on the run's message; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.google_genai` | ✅ | ✅ | from `agent_config()`, one `support.run(message)` per user message: `run.system` carries the skill list, `run.tools` (automatic function calling) or `run.tool_params` (your own loop) the `load_skill` tool, answered by `run.tool_result(call)`; routed on the run's message; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.openai` | ✅ | ✅ | from `agent_config()`, one `support.run(message)` per user message: `run.system` carries the skill list, `run.tools` (Chat Completions) or `run.response_tools` (Responses API) the `load_skill` tool, answered by `run.tool_result(call)`; routed on the run's message; bodies arrive via `load_skill` unless the tool is off |
| `decimalai.claude_agent_sdk` | ✅ | ✅ (MCP tool) | from `agent_config()`, one `support.run(question)` per query: `run.query()` sets the system prompt (the saved prompt, then the skill list) and adds the `load_skill` tool as an in-process MCP server; bodies arrive via `load_skill`. `skills_plugin()` is the separate disk path: Claude Code loads installed skills itself |
| generic (`@decimalai.trace`) | ❌ disk-only | ❌ | no prompt-assembly hook; install skills with `decimalai skills add` for a runtime that loads them from disk |

Honest-measurement note: list-only (loader on, no body injection, no `load_skill` tool) means the model sees that a skill *exists* but never its content. Usage from that channel counts as **offered**, not **activated** — don't expect activation stats from prompt-injection-only setups.

### Other Ways to Use Skills (No SDK)

Every published skill is reachable without installing anything:

- **Web copy-paste** — open any skill's scorecard page on [app.decimal.ai/skills](https://app.decimal.ai/skills), hit **Copy SKILL.md**, and paste it into your repo.
- **Raw URLs** — `https://app.decimal.ai/s/<slug>/SKILL.md` serves the raw markdown (version-pinned: `/s/<slug>@<version>/SKILL.md`); `https://app.decimal.ai/s/<slug>.json` serves machine-readable metadata (lift summary, benchmark models, trust/safety bands); `https://app.decimal.ai/llms.txt` indexes the registry for agents.
- **CLI pull (no account)** — `decimalai skills pull <slug>` copies the skill's folder (SKILL.md and its bundled files) to disk; no fork, no signup, and nothing updates it later. `decimalai skills add <slug>` installs it into a project instead, locked and updatable (public skills need no key).
- **MCP server** — search and read skills from any MCP client (`pip install decimalai-mcp`).

See the full [SDK Skills Reference](https://docs.decimal.ai/sdk/python) for all methods.

## What It Does

- **Skills from the registry** — Find a skill by what it does, read its test results, and add it to your project: `decimalai skills search`, `decimalai skills add`
- **`agent_config()`** — Gives your agent its prompt and skills, with or without a DecimalAI account
- **Auto-tracing** — Captures LLM calls, tool calls, and agent steps with zero code changes
- **Agent versioning** — Auto-detects tool schemas, prompts, models, and graph topology
- **Change detection** — Detects when your agent configuration drifts
- **Inline evals** — Run eval functions on every trace with `@decimalai.evals.eval`
- **Built-in deterministic scores** — `completion`, `has_output`, `tool_compliance`, `latency`, `token_efficiency`, attached by the **LangChain adapter only**: `decimalai.langchain.instrument(...)`, disabled with `instrument(..., builtin_evals=False)`. No other adapter attaches them today. These run **in your process**, not server-side — bare HTTP `POST /traces` does not auto-score.
- **Batch evals** — Run evals offline across historical traces
- **Dataset pull** — One-liner to download versioned training data: `decimalai.pull_dataset("ds_abc", "./data.jsonl")`
- **HuggingFace Hub** — Push datasets to HF Hub for instant Axolotl/Unsloth/TRL compatibility
- **Fine-tuning** — Launch fine-tuning jobs on OpenAI, Together.AI, or Gemini from the platform
- **Your own skills** — Auto-discover SKILL.md files and sync them to the platform
- **OTel compatible** — Export spans to any OpenTelemetry backend

## How it fits together

The SDK is the client for the hosted platform and the reference implementation of two open specs — everything it captures is portable by design:

```mermaid
flowchart LR
  A[your agent code] --> SDK["decimalai SDK<br/>traces + manifests"]
  SDK --> API["DecimalAI platform<br/>registry + SkillScore"]
  SDK -.->|implements| AV[agentversion spec]
  SDK -.->|implements| SE[skillevaluation spec]
  RC["regression-check<br/>CI action"] --> API
```

- [`agentversion`](https://pypi.org/project/agentversion/) — the open manifest spec (versioning, diffing, compatibility)
- [`skillevaluation`](https://pypi.org/project/skillevaluation/) — the open A/B spec for measuring a skill's lift
- [`regression-check`](https://github.com/decimal-labs/regression-check) — the GitHub Action that runs the per-PR structural check

## How does DecimalAI compare?

DecimalAI is not a tracing or eval-case platform — it's the structural layer that runs alongside one. LangSmith, Braintrust, and promptfoo watch your agent's *outputs*; DecimalAI versions its *structure* (tools + prompts + models + skills) and diffs every change against your recorded production traffic. Keep your eval tool; add the manifest layer under it.

| Capability | DecimalAI | LangSmith | Braintrust | promptfoo |
|---|---|---|---|---|
| Structural regression check against production traces — no eval cases to write | ✅ per-PR impact report ([regression-check](https://github.com/decimal-labs/regression-check)) | ❌ needs datasets; online evals score outputs | ❌ needs datasets; online scoring rates outputs | ❌ needs test cases you write |
| Whole-agent version manifest, diffable with an open spec | ✅ [agentversion](https://pypi.org/project/agentversion/) — tools + prompts + models + skills | Prompts only (Prompt Hub commits) | Prompts only (versioned prompts + experiments) | ❌ config versioning via your own git |
| Open A/B spec to measure a skill's lift — re-runnable by anyone | ✅ [skillevaluation](https://pypi.org/project/skillevaluation/) | ❌ | ❌ | ❌ |
| Skills registry with pre-publish security scanning | ✅ deterministic scan blocks unsafe skills before publish | ❌ | ❌ | ❌ |
| Output-quality evals: datasets, LLM-as-judge, playgrounds | ❌ by design — keep your eval tool alongside | ✅ | ✅ | ✅ |
| Adversarial red-teaming of your own app | ❌ | ❌ | ❌ | ✅ |
| Fully open source, runs 100% locally | Partial — SDK, Action, and specs are MIT / Apache-2.0; the platform is hosted | ❌ self-host is Enterprise-only | ❌ self-host is Enterprise-only | ✅ |

The regression demo (`decimalai demo regression`) runs the real pipeline on a **seeded reference agent** — its numbers are illustrative; run it yourself, then instrument your own agent for real ones. Competitor capabilities checked against each tool's public docs, August 2026.

## See what a change would break

<img src="https://raw.githubusercontent.com/decimal-labs/decimalai-python/main/docs/assets/sdk-demo.gif" alt="decimalai demo regression — seeding a reference agent, then the manifest-impact report: graded changes, risk breakdown, verdict" width="780">

The regression demo seeds a reference agent (v1 → v2 + a trace corpus) into your workspace and runs the exact pipeline a real PR check runs. It needs a free API key, from [app.decimal.ai/settings](https://app.decimal.ai/settings) — that's the only setup:

```bash
export DECIMAL_API_KEY="dai_sk_..."
decimalai demo regression
```

It prints an impact report: what your next change would break. Two related commands: `decimalai demo skills` seeds the ranked-skills demo workspace, and `decimalai compat-check support-agent` checks training-data compatibility across an agent's latest manifests.

The impact report it produces looks like this — captured with the SDK's `decimalai regression-check` against the seeded reference agent, trimmed:

```text
  🔍 Agent Regression Check — [Demo] support-agent

  Manifest changes:
    🟡 tool_renamed — lookup_price
    🟢 tool_added — refund_order
    🟡 prompt_section_rewritten — system_prompt  [major, 88.6% changed]
    🔴 model_changed — gpt-4o-mini  (gpt-4o-mini-2024-07 → gpt-4o-mini-2024-09)
    🔴 tool_removed — compare_competitors

  Training-data policy (default):
    prompt_section_rewritten (major) → replay — need re-running first
    model_changed (major) → drop — excluded from training
```

Everything above comes from a **seeded reference agent — illustrative, run it yourself**. On your own instrumented agent, each change is additionally checked against your recorded traces — a high/medium/low blast radius per trace, not just the structural diff. The API key is needed because the demo seeds data into a workspace on the platform; `decimalai demo reset` removes it all.

## Datasets & Training

### Pull Training Data

```python
import decimalai
decimalai.init()

# Pull the latest version to a local file
result = decimalai.pull_dataset("ds_abc123", "./training_data.jsonl")
print(f"Wrote {result['row_count']} rows")

# Pull a specific version
result = decimalai.pull_dataset("ds_abc123", "./data.jsonl", version="v2")
```

### Push to HuggingFace Hub

```python
# Push to HF Hub — instantly loadable by Axolotl, Unsloth, TRL
result = decimalai.push_to_hub("ds_abc123", "my-org/support-agent-sft")

# Now usable everywhere:
# from datasets import load_dataset
# ds = load_dataset("my-org/support-agent-sft")
```

### Load as HuggingFace Dataset (In-Memory)

```python
# Skip files — load directly into your training script
ds = decimalai.load_hf_dataset("ds_abc123")
# → Dataset({features: ['messages'], num_rows: 500})
```

### CLI

Pull the latest version:

```bash
decimalai datasets pull ds_abc123 -o ./training_data.jsonl
```

Pull one version, as Parquet:

```bash
decimalai datasets pull ds_abc123 -o ./data.parquet --version v2
```

Push to the Hugging Face Hub:

```bash
decimalai datasets push-to-hub ds_abc123 my-org/support-agent-sft
```

### Fine-Tuning Providers

| Provider | Models | Setup |
|----------|--------|-------|
| OpenAI | GPT-4o, GPT-4.1-mini | Dashboard or API |
| Together.AI | Llama 4, Qwen 3, DeepSeek R1, Mistral | Dashboard or API |
| Gemini | Gemini 2.5 Flash/Pro | Dashboard or API |

## Supported Frameworks

LangChain / LangGraph, OpenAI Agents, the Claude Agent SDK, Pydantic AI, Google ADK, the Anthropic, OpenAI and Gemini APIs, LlamaIndex, CrewAI, OpenTelemetry (`init(otel=True)`), and any other framework through `@decimalai.trace()`.

What each one records, how skills reach its model, its own skill loader, and whether `decimalai.evaluate()` can run it are in one table: [All frameworks](https://docs.decimal.ai/sdk/python/frameworks#capability-comparison). It is generated from this SDK's framework registry (`decimalai/_frameworks.py`), so it changes when the SDK does. Each framework's setup is on its own page there.

Tracing a direct LLM SDK with no agent framework? Use the provider flags: `init(openai=True)`, `init(anthropic=True)`, or `init(google=True)`.

## Examples

See the [`examples/`](https://github.com/decimal-labs/decimalai-python/tree/main/examples) directory for runnable notebooks with **Open in Colab** badges:

| Notebook | Description | Colab |
|----------|-------------|-------|
| [Quickstart](https://github.com/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart.ipynb) | Full version-aware loop — no LLM key needed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart.ipynb) |
| [LangChain](https://github.com/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart_langchain.ipynb) | Instrument a LangChain agent | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart_langchain.ipynb) |
| [OpenAI Agents](https://github.com/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart_openai_agents.ipynb) | Instrument an OpenAI Agents app | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/quickstart/quickstart_openai_agents.ipynb) |
| [Evaluations](https://github.com/decimal-labs/decimalai-python/blob/main/examples/evaluations/builtin_evaluators.ipynb) | Run built-in evaluators on traces | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/evaluations/builtin_evaluators.ipynb) |
| [Datasets](https://github.com/decimal-labs/decimalai-python/blob/main/examples/datasets-and-training/build_sft_dataset.ipynb) | Build SFT training datasets | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/datasets-and-training/build_sft_dataset.ipynb) |
| [Pull & Push](https://github.com/decimal-labs/decimalai-python/blob/main/examples/datasets-and-training/pull_and_push.py) | Pull datasets locally, push to HuggingFace Hub | — |
| [Version-Aware Loop](https://github.com/decimal-labs/decimalai-python/blob/main/examples/version-aware-loop/manifest_change.ipynb) | Detect manifest changes and impact | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/decimal-labs/decimalai-python/blob/main/examples/version-aware-loop/manifest_change.ipynb) |

## Open standard: agentversion

The manifests this SDK captures are [`agentversion`](https://pypi.org/project/agentversion/) manifests — the open spec for agent versioning, diffing, and compatibility decisions that DecimalAI is built on. `export_manifest` hands a captured manifest to the OSS tooling, so you can diff and gate it in CI with **no platform account**:

```python
import decimalai
from decimalai.schema.manifest import extract_from_config
from agentversion.diff import diff_manifests              # pip install agentversion
from agentversion.compatibility import classify_compatibility

snap = extract_from_config(agent_name="support-agent", prompts={...}, models={...})
manifest = decimalai.export_manifest(snap)                # → an agentversion manifest dict
print(classify_compatibility(diff_manifests(last_prod, manifest)).recommended_decision)
```

You can reproduce the platform's diffs and verdicts entirely outside DecimalAI — the SDK is the convenience layer over the open standard.

## FAQ

<details>
<summary><strong>How is this different from LangSmith / Braintrust / Weave?</strong></summary>

They watch your agent's outputs — traces, eval scores, feedback. DecimalAI watches its structure: a versioned manifest of tools + prompts + models + skills, diffed against your recorded traffic. Tracing answers "what happened," evals answer "how well," this answers "is this data still usable now that the agent changed?" It's not either/or — DecimalAI runs alongside them, and we recommend keeping your tracing tool.
</details>

<details>
<summary><strong>Isn't the regression check just a linter?</strong></summary>

A linter checks code against static rules someone wrote. This checks an agent change against your actual production history: for each recorded trace, did it depend on a surface this change touches? There's no ruleset to write or maintain — your traffic is the ruleset. The output isn't "style violation," it's "these conversations will break and this slice of your training set is now stale."
</details>

<details>
<summary><strong>Are the demo's numbers real? Whose traffic is that?</strong></summary>

The demo runs on a seeded reference agent built for the demo — not a customer's traffic. The pipeline is the real one; the numbers are illustrative, and we say so everywhere they appear. When you run the check on your own instrumented agent, it's your traffic in your workspace.
</details>

<details>
<summary><strong>Is the "lift" number on a skill real? Can I reproduce it?</strong></summary>

The measurement spec is open: same task set run in two arms (with the skill injected vs. without), same model, conformance-graded, with a minimum case count, a never-hurt check, and a negative control. `pip install skillevaluation` and re-run any published number. The honest state today: a skill with no benchmark shows no number. A benchmarked skill's page shows how many test cases passed with the skill and without it, and the model and the version that were measured. No skill is claimed as measured unless that spec produced its number.
</details>

<details>
<summary><strong>What data leaves my machine? Do you run my agent?</strong></summary>

DecimalAI never runs your agent and never holds your LLM API keys. The SDK sends traces to your workspace; the PR check is a read query over your own trace store — zero LLM calls. The optional `mode=real` call-replay uses your key, on your opt-in, for same-provider swaps only. Everything the SDK sends is visible in your dashboard and exportable.
</details>

<details>
<summary><strong>Do I need an account?</strong></summary>

For the regression check and tracing, yes — a free API key (traces have to live somewhere). Without any account you can still: browse the [registry](https://app.decimal.ai/skills), pull any published skill with `decimalai skills pull <slug>`, and diff agent manifests fully locally with [`agentversion`](https://pypi.org/project/agentversion/).
</details>

<details>
<summary><strong>Can I self-host? Why isn't the whole platform open source?</strong></summary>

The measurement layer is open on purpose: [`skillevaluation`](https://pypi.org/project/skillevaluation/) (the A/B eval spec + runner) and [`agentversion`](https://pypi.org/project/agentversion/) (the manifest spec) are on PyPI, and this SDK and the [GitHub Action](https://github.com/decimal-labs/regression-check) are MIT. Every number published is checkable without trusting us. The hosted platform — the trace store, the registry, the scanning pipeline — is not open source; charging for hosting is how a solo-founder project survives. Worst case, you lose a vendor, not your history: the specs are open and your traces are exportable.
</details>

<details>
<summary><strong>Why should I trust the security scanner?</strong></summary>

Don't trust it — test it. The first-tier scan is deterministic and findings are shown in full; we planted a skill with a hidden reverse shell against our own registry and it was blocked with 2 critical findings, no human in the loop. And the honest part: a scan is a floor, not a guarantee — which is why there's an intent-review tier on top, an appeal path for authors, and no "0 false positives" claim anywhere.
</details>

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests/ -q --ignore=tests/test_langchain_compat.py
ruff check decimalai/ --select I,E,W,F --ignore E501,E402,F821,F841
git grep -nE 'decimal[-_]ai'
```

Run these before opening a PR. The last one must find nothing: the package is `decimalai`, with no separator. CI runs the same commands, plus the LangChain compatibility matrix in `tests/test_langchain_compat.py`. See [`AGENTS.md`](https://github.com/decimal-labs/decimalai-python/blob/main/AGENTS.md) if you're pointing an AI coding agent at this repo.

## Documentation

Full docs at [docs.decimal.ai](https://docs.decimal.ai)

## License

MIT — see [LICENSE](https://github.com/decimal-labs/decimalai-python/blob/main/LICENSE) for details.

---

[Docs](https://docs.decimal.ai) · [Registry](https://app.decimal.ai/skills) · [SDK](https://github.com/decimal-labs/decimalai-python) · Specs: [agentversion](https://github.com/decimal-labs/agentversion) · [skillevaluation](https://github.com/decimal-labs/skillevaluation) · [regression-check](https://github.com/decimal-labs/regression-check)

### Optional runtime evidence

Authenticated applications can enable bounded metadata evidence with
`decimalai.init(api_key=..., evidence=True, evidence_directory="/private/evidence")`.
It keeps a separate durable local spool and uploads only when the server advertises
`/api/v1/evidence/capabilities` with the supported after-commit receipt contract.
Collection is off by default; offline, manifest-only and keyless starter work gains
no uploads. Credentials, prompts, answers and skill bodies are never evidence
payloads. Missing capability or a transport failure retains pending events without
retrying your model work. Uploaded client reports do not themselves verify source
activation, business publication, retirement or account deletion.
