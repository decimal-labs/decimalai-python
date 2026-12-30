# Framework conformance

One contract. Every framework. Asserted on the wire.

## Why this exists

This repo has 626 adapter tests across 49 files and **not one of them makes an
HTTP-level assertion**. Every one drives a mock, so "it works" has only ever
meant "it called our fake as expected". That is how the LlamaIndex adapter
shipped for months emitting zero traces with a fully green suite.

A conformance test asserts that an implementation satisfies a **contract**, not
that it called a function. The contract here is:

> Running the framework's documented snippet produces a trace **on the wire**
> that satisfies these properties.

One spec, many implementations. Four rules make that real:

1. **One shared set of assertions, applied to every framework.** They all live
   in `contract.py`. A framework gets a *driver* — how to run its documented
   snippet — and never its own assertions. `test_drivers_contain_no_assertions`
   enforces this structurally.
2. **Assert the wire.** The adapter talks real HTTP to `probe.py`, a real server
   that validates the ingest contract the way the backend does. No mock
   transports, no monkeypatched senders.
3. **Hermetic by default.** Tier A needs no provider key and no platform
   backend, so it runs on every commit. Nearly every defect worth catching —
   emits nothing, missing `manifest_id`, flat spans, previews that are role
   names, `routing_id` absent, concurrency cross-contamination, cwd pollution —
   is visible at the wire with a stub model.
4. **Nobody gets left out.** `test_coverage.py` fails when a framework is
   advertised and has no driver. There is no ledger, no allow-list and no
   "we'll add it later" — see [Coverage guard](#coverage-guard-the-anti-drift-part).

**Red rows are the product, not a bug.** Most frameworks fail several contract
items today. Each one is a finding about an adapter, recorded and left red on
purpose. Do not "fix" a red row by weakening `contract.py` unless the contract
itself is wrong for *every* framework.

## Running it

There is no Makefile in this repo. The matrix is graded in **two environments**
(see [Two environments](#two-environments) for why), one command each:

```bash
# openai 3 — every driver except crewai and adk
pip install -e ".[dev,conformance-tests]"
DECIMAL_TEST_ENV=openai3 python -m pytest tests/conformance -q -rs -m conformance

# openai 2 — crewai and adk, in a SEPARATE venv (it cannot share one with the above)
pip install -e ".[conformance-tests-openai2]"
DECIMAL_TEST_ENV=openai2 python -m pytest tests/conformance -q -rs -m conformance

# ~40s each; -rs prints every N/A reason, and names the drivers graded in the other
# environment. -m conformance is required — the marker is deselected by default so
# this suite never shares a process with the unit suite (it mutates adapter globals
# on purpose). Add DECIMAL_CONFORMANCE_REQUIRE_ALL=1 to make every driver that
# BELONGS to the environment a hard requirement, the way CI runs it.
```

Other useful forms:

```bash
pytest tests/conformance/test_coverage.py -m conformance   # the anti-drift guard alone; no framework needed
pytest tests/conformance -k langchain -m conformance       # one framework's whole column
pytest -m 'not conformance'                  # everything else, without this
```

A bare `pytest` from the repo root does **not** collect Tier A: the default
`addopts` deselects `conformance` along with `integration`, `live_llm` and
`conformance_live`. That is why every command above passes `-m conformance`,
and why the CI job does too — without the marker, `pytest tests/conformance`
selects zero tests and exits green.

The deselection is not the "exists but never runs" trap that let an adapter
ship emitting nothing. This suite runs as its own required CI job on every
push and PR, and nightly against newest frameworks. It is deselected from the
unit run for a specific reason: it deliberately does not reset adapter globals
between phases — sticky process-global state is a defect it exists to catch —
and those globals leak into the unit suite, turning 11 pre-existing failures
into 18. Each driver already runs in its own child process so drivers cannot
contaminate *each other*; the remaining boundary is with the unit suite.

Every run ends with the conformance matrix: item × driver, PASS / FAIL / N/A,
each with the reason. Set `DECIMAL_CONFORMANCE_REPORT_JSON=<path>` to also get
it as JSON (the release gate does this so its report can name the drivers that
did not run).

## Two environments

No single environment can install every framework the SDK supports. Upstream has
split on openai 3: openai-agents and pydantic-ai-slim[openai] need `openai>=3`,
while crewai, litellm and llama-index-llms-openai still pin `openai<3`. So:

| `DECIMAL_TEST_ENV` | Built by | Drivers it must run |
|---|---|---|
| `openai3` (the default when unset) | `pip install -e ".[dev,conformance-tests]"` | langchain, openai-agents, pydantic-ai, anthropic, claude-agent-sdk, llamaindex, generic-otel |
| `openai2` | `pip install -e ".[conformance-tests-openai2]"` | crewai, adk, llamaindex, generic-otel |

ADK sits in the openai 2 world for one reason: its driver's stub model is LiteLLM's
custom provider, reached through ADK's `LiteLlm`, and litellm pins `openai<3`.
google-adk itself installs in both, and its unit tests and `J1` journey run in the
openai 3 one. llamaindex and generic-otel need neither openai, so both grade them.

A driver is never graded against a framework older than the SDK's floor. Each
names the distributions whose floor gates it (`Driver.frameworks`), the floors
are read from `pyproject.toml` itself (`floors.py`), and one installed below its
floor makes the driver unavailable with that reason — NOT RUN, and under
`DECIMAL_CONFORMANCE_REQUIRE_ALL=1` a failure in an environment the driver
belongs to. It exists because a driver runs wherever its imports resolve: an
openai 2 environment held openai-agents 0.20.0 (openai-agents needs openai 3 from
0.21), and its column was being graded there, against a release the SDK dropped.

The map lives in `environments.py` (`DRIVER_ENVS`), and `test_coverage.py` fails on
a driver that is in no environment. With `DECIMAL_CONFORMANCE_REQUIRE_ALL=1`, a
driver that belongs to the current environment and cannot import its framework is
a failure; a driver that belongs only to the other one is named on every run
(`test_drivers_graded_in_another_environment_are_named`) and graded by the other
job. An unknown `DECIMAL_TEST_ENV` value fails the run rather than defaulting.

`DECIMAL_TEST_ENV=openai2` also narrows the **unit** suite to the files that need
the openai 2 packages (`tests/conftest.py`, `OPENAI2_UNIT_TESTS`: the CrewAI,
LiteLLM-evals and LlamaIndex tests), and refuses to start when those packages are
missing, so that slice cannot pass by skipping:

```bash
DECIMAL_TEST_ENV=openai2 .venv-openai2/bin/python -m pytest tests/ -q
```

`bin/wt land` runs it whenever the checkout has a `.venv-openai2`, and warns loudly
when it does not (the landing gate's per-repo suite definition).

## Where it runs

| Lane | What it is | Blocks? |
|---|---|---|
| `.github/workflows/ci.yml` jobs `conformance` + `conformance-openai2` | Tier A on every push and PR, one job per environment. No secrets. | yes — `publish.yml` requires both |
| `.github/workflows/ci.yml` job `test-openai2` | the openai 2 slice of the unit suite | yes — `publish.yml` requires it |
| `.github/workflows/conformance-latest.yml` (`openai3`, `openai2` legs) | Tier A against the **newest** frameworks, nightly | no — advisory, one issue per environment |
| `make ci-workflows` (platform) | the same jobs, executed locally from the same YAML | yes |
| `make release-gate` → phase P0 | Tier A inside the pinned release gate | yes — openai 3 environment only, until the gate grows a second venv |
| `make release-gate-conformance` | phase P0 alone, ~90s, no key, no backend | yes — same caveat |
| `make release-gate-latest` (canary) | Tier A against the **newest** frameworks | no — advisory |

the local CI runner needed no change to pick the jobs up: it parses each
repo's workflow YAML and runs the same `run:` blocks, so adding a job was
enough.

The openai 3 job runs the coverage guard **before** installing the frameworks —
"somebody added a framework and skipped the driver" then fails in seconds rather
than after a multi-minute install. It is environment-independent, so one job runs
it for both. Both jobs set `DECIMAL_TEST_ENV` and
`DECIMAL_CONFORMANCE_REQUIRE_ALL=1` for the matrix, which turns "a driver that
belongs here could not import its framework" from a silent skip into a failure.

## Adding a framework

You write a driver; you do not write assertions.

1. Create `drivers/<name>.py` with a stub model, a `run(ctx)` that executes the
   framework's **documented** snippet, and a module-level `DRIVER = Driver(...)`.
2. Add `"<name>"` to `DRIVER_MODULES` in `drivers/__init__.py`.
3. If the docs capability table gained a row, add its slug to
   `ADVERTISED_SNAPSHOT` in `drivers/__init__.py`. If the framework arrived as a
   `pyproject.toml` extra or an `init()` flag, add it to `EXTRA_SLUGS` /
   `FLAG_SLUGS` in `test_coverage.py`.
4. Add its distribution to the `conformance-tests` extra in `pyproject.toml`, so
   CI actually installs it. (A missing install means the driver reports NOT RUN,
   which `DECIMAL_CONFORMANCE_REQUIRE_ALL=1` turns into a CI failure.)
5. Run `pytest tests/conformance -m conformance`. Whatever the adapter gets wrong now fails.
   **That is the correct outcome, not a broken test.**

You do not have to remember any of that: every coverage failure prints the whole
recipe, with the file to create and the lines to add.

The whole driver surface:

| Field | Meaning |
|---|---|
| `name`, `covers`, `requires`, `entrypoint` | identity, docs rows covered, imports needed, entry point exercised |
| `capabilities` | which contract items apply; every `False` needs a printed reason |
| `run(ctx)` | the documented snippet, once |
| `run_concurrent(ctxs)` | N lanes at once — `fanout_threads(run)` is one line |
| `run_error(ctx)` | a run that fails partway through |
| `run_degenerate(ctx)` | a run with no model and no tools |
| `run_skills(ctxs)` | the skills rail, one run per lane |
| `run_nested(ctx)` | the snippet once more, with `trace_observer(ctx)` as the adapter's `on_trace` — the harness wraps it in its own `decimalai.start_trace()` |
| `run_unnamed(ctx)` | the rail on an agent the framework does not name the DecimalAI way (required with a rail) |
| `run_conversation(ctxs)` | two turns of one conversation, `ctxs[1]` carrying `ctxs[0]`'s history (required with a rail) |
| `shapes` | second documented shapes, each a `Shape(name, doc, run, lanes, routed)` |
| `frameworks` | the distributions whose `pyproject.toml` floor gates the driver |

Everything a driver needs arrives on `Ctx`, and the contract asserts against the
**same** `Ctx`. The sentinels are load-bearing: `ctx.prompt_sentinel` must go
into the prompt, `ctx.reply_sentinel` must be what the stub model answers,
`ctx.tool_name` must be the tool called. That is how "the preview said
`system`" and "the preview was `<object at 0x7f…>`" get caught without the
contract knowing anything about the framework.

Use the shared helpers rather than inventing your own text — `stub_script(ctx)`,
`tool_result(ctx, query)`, `user_message(ctx)`, `SYSTEM_PROMPT`,
`STUB_MODEL_NAME`, `fanout_threads(run)`. `stub_script` returns the scripted
turns (tool call, then answer) with fixed token counts, so **every** framework's
stub answers the same script and a contract item means the same thing
everywhere. The only genuinely framework-specific code left in a driver is
mapping `StubTurn` onto that framework's message object — in
`drivers/langchain.py` that is the ~40-line `_stub_model`, and the whole rest of
the file is the documented snippet itself. Two drivers do not even need that:
anything reaching its model through the `openai` SDK reuses
`drivers/_openai_wire.py`, a real HTTP server speaking the OpenAI wire format.

If a framework seems to need a special assertion, **the contract is wrong**.
Fix `contract.py` so every framework gets the fix.

## One driver, one process

Every adapter installs **process-global** instrumentation: module ContextVars,
langchain-core's global configure-hook list, an OTel global `TracerProvider`
that can only be set once, monkeypatched `__init__`s that cannot be undone. Run
every driver's phases in one process and whichever goes first decides what the
ones after it are allowed to observe — which produced *false* results in
both directions: a framework that emits fine graded as emitting nothing, a
known-red item graded green, and one driver's `manifest_id` stamped on another
driver's traces (a C2 rejection blamed on the wrong adapter).

So `isolation.py` runs each driver's phases in a **child process** — one per
driver, `sys.executable` with `PYTHONPATH` inherited — and brings only the
capture back as JSON. The probe lives in the child, because that is the process
the SDK's HTTP calls come out of. The parent imports no framework and runs no
driver code; it deserialises and grades, so `contract.py` stays the single place
assertions live.

Consequences worth knowing:

- Children run a few at a time (`DECIMAL_CONFORMANCE_JOBS`, default 4). Each has
  its own probe on its own port, so they cannot interfere; the cap keeps the
  timing-sensitive items (C8, C9) off a saturated machine.
- Only the drivers whose items were collected are run. `-k langchain` is one
  child and ~6s, not the whole matrix.
- A child that crashes or times out (`DECIMAL_CONFORMANCE_DRIVER_TIMEOUT`,
  default 900s) makes **every** item for that driver a hard error naming the
  driver, and the matrix prints `NOT GRADED — the driver process died`. It is
  never a skip: an ungraded driver reported as passed or skipped is the failure
  mode this tier exists to remove.
- What crosses the boundary is exactly what the contract reads: every phase's
  recorded requests (bodies verbatim), plus the probe state C6 and C8 query.
  `isolation.dump_payload` re-parses its own JSON and compares before shipping,
  so a field that does not survive the round-trip crashes the child instead of
  being graded.

## The phases

Run in order, in one process — the driver's OWN process — each in its own temp
cwd. Adapter module globals are deliberately **not** reset between them: running
two agents back to back is exactly where process-global state bites, and that is
a property of one driver's run, not something another framework may inject.

| Phase | What it is | Feeds |
|---|---|---|
| `main` | the documented snippet | C1 C3 C4 C5 |
| `repeat` | the same agent again | C7 |
| `second_agent` | `run` with a *differently named* agent | C6 |
| `degenerate` | no model, no tools | C7b |
| `error` | a run that fails | C10, C10b |
| `concurrent` | N lanes, distinct agents | C9 |
| `nested` | the snippet inside a `decimalai.start_trace()` the harness opens, with the suite's observer as `on_trace` | C4 C15 C16 |
| `skills` | the rail, N lanes, one agent | C8 |
| `unnamed` | the rail on an agent the framework does not name the DecimalAI way, under a new agent name | C18 |
| `conversation` | two turns of one conversation, the second carrying the first's history | C19 |
| `shape:<name>` | each second documented shape the driver declares (`drivers.Shape`) | S1 |

`skills` runs last among the first eight on purpose: on several adapters,
enabling the rail is an irreversible process-wide monkey-patch that would
double-trace every other phase. The three kinds of phase after it all run with
the rail already on. `DRIVER_MODULES` is ordered for the same reason — the
drivers that enable a process-wide OpenInference instrumentor run last.

C2, C6, C11, C12, C17 and C18 grade **every** phase, the new ones included.
`nested` runs before `skills`: on langchain the rail is a process-wide handler
that would trace the nested run a second time, beside the per-call handler
carrying the observer.

## The probe

`probe.py` is a real `ThreadingHTTPServer` implementing the endpoints the SDK
actually calls — discovered by reading `decimalai/_client.py` and
`decimalai/skill_router.py`, not guessed:

`GET /auth/verify` · `POST /traces` · `POST /traces/batch` ·
`POST|GET /manifests` · `GET /manifests/{id}` · `POST /skills/route` ·
`GET /skills/menu` · `GET /skills/{name}/body` · `GET /skills/hashes` ·
`GET /skills` · `GET /skills/{name}` · `POST /skills/sync` ·
`GET /agents` · `GET /agents/{name}/skills` · `GET /agents/{name}/prompt`

The last three are the journey's (J1): the three calls `decimalai init <name>`
makes, ported from the platform's own agent handlers rather than invented.
The list one is deliberately **unpaginated**, because `init` never sends a
`limit` on purpose — one activates a truncating path whose ordering drops the
never-traced UI-created agent the command exists to find. And
`/agents/{name}/skills` deliberately returns subscriptions **without bodies**,
exactly as the backend does, which is what makes J1's body-sentinel clause
falsifiable: the scaffold cannot learn a skill body from that route, so a body
in front of the model got there through the rail.

Anything else 404s and lands in the request log, so a driver that depends on an
unmodelled endpoint shows up as a 404 rather than a mystery.

Two behaviours matter:

**It rejects what the backend rejects.** `validate_trace_payload` is a port of
`the platform's trace-ingest validator` (plus the
manifest-exists / trace-id-shape / duplicate-id checks at the top of
`ingest_trace`). "The backend 400s this" is the defect class a mock can never
catch.

**The port cannot silently rot.** `test_backend_validator_has_not_drifted`
re-derives a fingerprint of the backend's validator whenever the platform repo
is on disk, and fails when it moves. Scope caveat, stated plainly: the
fingerprint covers the two validator functions and the four constants they read,
**not** the manifest/trace-id rules that live inside the 200-line `ingest_trace`
— hashing that whole function would churn on every unrelated edit and the guard
would be switched off within a month. Re-read those by hand when the guard
fires.

**It answers routing the way the platform does.** `POST /skills/route` and
`GET /skills/menu` return the platform router's own shapes, field for field:
`strategy` is `smart_routing` or `full_menu` (the only two values the platform
sends), `query_ranked` says whether the order is about the query, and the
prefix/tail split (`stable_menu`, `menu_instruction`, `routing_hint`,
`stable_menu_skills`) rides beside a `prompt_fragment` rendered as the
platform renders it. Those fields are not decoration: the SDK injects a skill
body only when `query_ranked` is true, and the langchain adapter builds its
prompt from the split. `/route` answers as the platform's hybrid-retrieval path
does (`query_ranked` true whenever a row came back); it does not port the
show-all-under-budget short-circuit, where a two-skill workspace whose skill
names share no word with the prompt is — correctly — not ranked, and every
injected-delivery cell would grade the router's refusal instead of the adapter's
channel. Measured: with `query_ranked: false` on `/route`, all four openai 3
`D1[injected]` cells go red, so those cells grade injection on a ranked result
and nothing weaker. `test_probe_router_matches_the_platform` re-reads the
platform's router source whenever the platform repo is beside this one and fails
when a strategy, a field the probe sends, `query_ranked` or the menu instruction
text moves.

**Routing provenance.** The probe records which query each `routing_id` was
minted for, and every routing request lands in its log with the `agent_name` it
named. That turns "two lanes happened to collide" into a deterministic
statement — *this run reports a routing decision the router made for that other
run* — and is what C18 and C19 join traces against.

## The contract (v1)

| Item | Asserts |
|---|---|
| C1 `emits` | at least one trace reaches the wire |
| C2 `ingest_valid` | every trace passes the backend's own validation |
| C3 `llm_calls` | model name present; token fields present and plausible |
| C4 `content` | previews and `rendered_input` carry the real prompt/completion text, and every model call of a run (`main`, `nested`) is recorded with the question it was given, not only the first |
| C5 `structure` | >1 span, ≥1 parent link, distinguishable names; a tool's step goes by the name the agent's version lists the tool under |
| C6 `identity` | the trace names the agent asked for, carrying *that* agent's manifest |
| C7 `manifest_stable` | the same agent run twice mints one manifest version |
| C7b `manifest_no_fabrication` | a degenerate run fabricates no manifest change |
| C8 `skills_rail` | `routing_id` present and per-run; offered names recorded and actually in the prompt |
| C9 `isolation` | N concurrent runs, N traces, no cross-contamination |
| C10 `error_path` | a failing run produces exactly one trace, marked errored, that says why it failed and gives no answer |
| C10b `error_question` | a failing run says what it was asked |
| C11 `no_side_effects` | nothing written into the working directory |
| C12 `loud_failure` | a phase that emits nothing, or a trace the backend refuses, is never silent |
| C13 `skills_activation` | nothing is recorded as activated that the model did not itself ask for |
| C13b `skills_activation_recorded` | a body the model *did* pull is not silently dropped |
| C14 `skills_body_delivered` | a skill's **body** reached the model, by any channel |
| C15 `invocation_observer` | the adapter's `on_trace` is handed each run's trace once — a detached `RunTrace` matching the wire — and an observer that raises costs neither the run nor its trace |
| C16 `parent_link` | a run made inside the caller's `decimalai.start_trace()` ships as that trace's child (`parent_trace_id`) |
| C17 `tool_result` | a tool call recorded as done (`status=success`) carries what the tool returned, and one whose result the model was given back is recorded as done, with one step of the run |
| C18 `routed_as_traced` | the agent a run is routed for is the agent its trace is filed under — including an agent the framework does not name |
| C19 `conversation_routed` | every turn of a conversation is routed, on that turn's own message, and a conversation the program named is one session |
| D1 `delivery_channel` | …and each channel delivers **on its own**, with the other switched off |
| S1 `entry_shape` | a second documented way into the framework constructs, ships one trace per run under the agent asked for, with its answer and every model call's question and tokens, and is routed |
| J1 `journey` | the whole path: an agent on the platform → `decimalai init` → a file that runs → its prompt and a skill body in front of the model |

C7b is the second clause of C7, split out so a framework with no degenerate form
can declare that one clause N/A without silencing the first. C10b is split from
C10 the same way, for a framework that writes a request down only once it is
answered.

C13 and C13b grade the third rung of the skills ladder — *offered*, *delivered*,
*activated* — from opposite sides, and the asymmetry is deliberate. A fabricated
activation is strictly worse than a missing one: downstream it is
indistinguishable from a real one, it becomes a `TraceSkillActivation` row, and
it is blended back into ranking, so a skill that was merely pasted into a prompt
gets promoted over one that was used. C13 therefore applies to every rail; C13b
is declared N/A on a prompt-injection-only rail, where the model has no way to
ask for a body at all. Neither claims more than it measures: the strongest thing
either proves is that the model **asked for the body**, not that the skill
changed the output.

C15 and C16 grade the CALLER's side of a run, and share one flag,
`has_invocation_observer`, because they are one hand-over. An application wraps a
framework run in work of its own and needs the run's trace back: the adapter
mints that trace's id where the caller cannot see it, and it is the trace the
platform writes the run's usage receipt against (C15). And that trace has to be
filed under the caller's: the router stamps a delivery onto the caller's
enclosing trace too, and the platform credits the use once only for a linked
child (C16). The observer the `nested` phase hands over is the suite's own
(`drivers.trace_observer`): it records what it is given, edits it, then raises —
so one run grades the argument, the copy and the isolation. The phase also leaves
the CrewAI spans to `decimalai.flush()`, which is how a short-lived process gets
that trace before it reports. The flag is not declared by judgement:
`test_coverage` reads it off each adapter's own surface (a named `on_trace` on
its `instrument()`, or on what replaced it: ADK's `DecimalaiPlugin`, Anthropic's
`agent_config()`), so the five adapters without an observer are N/A until the commit
that gives them one — and that commit is graded on the link too.

Exact token counts are **not** asserted here — a stub model's numbers are
arbitrary. Presence and plausibility are Tier A's job; exact counts are Tier B's.

### The 2026-10-13 audit's silent failures (C17, C18, C19, S1)

Each of these went live with a cell that was red on the code before the Phase 1
fixes and green after them, run with the same task environments:

| Cell | The defect it is red for |
|---|---|
| `adk:C17` | every ADK tool call was recorded as `success` with `result: null` |
| `langchain:C18` | a run named per call (`CallbackHandler(agent_name=...)`) was routed as the process's install name |
| `pydantic-ai:C18` | an unnamed `Agent` was routed as `agent`, the variable name Pydantic AI infers |
| `pydantic-ai:C19` | the second turn of a `message_history=` conversation was never routed |
| `adk:S1[app_runner]` | `Runner(app=App(...))`, the `adk web` shape, raised `ValueError` after the global install |
| `openai-agents:S1[sandbox_agent]` | a `SandboxAgent` run made zero router calls |
| `openai-agents:S1[init_flag_then_instrument]` (`init_flag_then_load_agent` since 0.18) | `init(openai_agents=True)` then `instrument()` shipped every run three times |
| `anthropic:S1[messages_stream]` (a hand-written `agent_config()` loop since 0.23) | `messages.stream()` got no skills |

**C17** reads every `llm_calls[].tool_calls[]` entry in every phase. A record
that says the call **finished** must carry what the tool returned; a record the
adapter only saw REQUESTED is written `status=running` and is not asked for a
result it never had. `ToolCallRecord.status` defaults to `success`, which is
exactly how a resultless record ends up claiming a success. But a later model
call of the same run that carries what the tool returned shows that it ran. So
that call must be finished, and the run must have one step for it: up to 0.32 a
hand-written loop's own tools read as still running, for ever, and C17 passed.

**C18** joins each trace's `routing_id` to the routing request that minted it
(the probe's own log: the `agent_name` in the `POST /skills/route` body or the
`GET /skills/menu` query) and compares that name with the trace's
`agent_name`. Routing is agent-scoped on the platform, so a run traced as one
agent and routed as another (or as none) is offered none of its own skills, and
nothing anywhere errors. Every rail driver has a `run_unnamed` hook for the case
that bit: an agent the framework does not name the DecimalAI way, under an agent
name no earlier phase used, with the DecimalAI name given once, where the
adapter documents taking it.

**C19** runs two turns of one conversation in whatever form the framework
documents (`message_history=`, the previous result's input list, the same ADK
session, a message list) and requires a routing decision per turn, minted for
that turn's own message — read from the probe's record of the query each
routing id was minted for. Where the program gives the conversation a name
(`Driver.conversation_named_by`: LangGraph's `thread_id`, the ADK session,
`RunConfig(group_id=...)`, `conversation()`), both turns must be filed under
one `session_id`.

### The shape axis (S1)

C1–C19 grade each framework's MAIN documented snippet. Frameworks document more
than one way in, and the audit found the other ways broken while the main one
was green. A driver names the second shapes it knows as `drivers.Shape` entries;
each runs as its own phase (`shape:<name>`, last of all) in the SAME child
process as the per-driver matrix, and `contract.grade_shape` holds it to the run
contract: it constructs and runs without raising, every run ships exactly one
accepted trace under the agent asked for with the whole answer and each model
call's tokens, and a `routed` shape has its own
routing id on each trace and the offered menu in front of the model. Its cells
are (driver, shape) pairs, like the delivery axis's (driver, mode): a driver
with no second shape has no cell rather than an N/A.

Today's shapes: `adk:app_runner` (`InMemoryRunner(app=App(...))` as `adk web`
builds it, then `Runner(app=App(..., plugins=[DecimalAIPlugin(...)]))`, both
after the global install) and `adk:streaming` (`StreamingMode.SSE`, whose answer
comes in pieces and then whole), `crewai:akickoff` and `crewai:stream` (one job
each, which the instrumentor saw as several runs), `openai-agents:sandbox_agent`,
`openai-agents:init_flag_then_load_agent`, and Anthropic's three:
`anthropic:messages_create_loop` and `anthropic:messages_stream` (a hand-written
loop inside `agent_config(name).run(message)`, taking `run.tool_params` and
answering `load_skill` with `run.tool_result(block)`, over `messages.create()` and over
`messages.stream()`) and `anthropic:async_tool_runner` (`async with` around the
async Tool Runner); the raw OpenAI SDK's two, `openai:responses_api_loop` (the same
run on the Responses API, `run.response_tools`) and `openai:async_chat_loop` (`async
with` around an `AsyncOpenAI` loop answering with `await run.atool_result(call)`); and
`langchain:hand_built_graph` (a `StateGraph` whose model node takes
`support.system_message(...)` and binds `support.tools`, the most common LangGraph
shape, which has no middleware to take); and the Gemini API's two,
`google-genai:hand_written_loop` (a `generate_content` loop taking `run.tool_params` and
answering with `run.tool_result(call)`) and `google-genai:async_chat` (`async with`
around a `client.aio` chat with automatic function calling). The Gemini driver's stub is
`drivers/_gemini_wire.py`, reached through `HttpOptions(base_url=...)`; its tracing half
is `init(google=True)`, which had no driver until 0.25.

### The delivery axis (D1)

C1–C19 grade one capture per driver, in whatever configuration that adapter
resolves to on its own. D1 is a **second axis over the same capture style**: one
child process per *(driver, body channel)*, with the **other channel switched
off** in that process's environment.

| | `injected` | `tool_loaded` |
|---|---|---|
| what carries the body | the router pastes it into the prompt | the model pulls it with `load_skill` |
| what is switched off | `DECIMALAI_LOAD_SKILL_TOOL=0` | `DECIMALAI_INJECT_SKILL_BODY=0` |
| langchain / crewai | graded | N/A — framework limit, re-proven every run |
| openai-agents / pydantic-ai / adk / anthropic | graded | graded |

Why it exists: C14 asks whether a body reached the model **at all**, which closes
"zero channels". The defect that produced C14 was *arithmetic* — langchain had
`inject_skill_body` defaulting False **and** no `load_skill` tool, and each half
was defensible alone. D1 closes the next shape of the same hole: one channel
contributing nothing while the other covers for it. Until this axis existed,
`inject_skill_body` appeared **zero times** in the whole suite — the body channel
had never been varied, so there was no cell for it to be wrong in.

Both settings are public SDK surface (`init(inject_skill_body=…)`,
`init(load_skill_tool=False)` / the two env vars), so every cell is a
configuration a user can actually be in — and every cell is also a **kill-switch
test**: the off channel must really be off, or the caller cut a token cost they
did not cut.

A separate process per mode is not tidiness. `DecimalConfig` reads the
environment once, at construction, and each adapter freezes the answer into a
module-level `SkillRouter` singleton, so a second mode in the same process would
be graded against the first mode's router.

**An N/A here has to prove itself on the run.** `Capabilities.__post_init__`
enforces that a reason *exists*, never that it is *true* — which is how C13b came
to be N/A on langchain by a sentence that was accurate and *was the defect*. So a
`FrameworkLimit` carries a file and a marker instead of prose, the driver ASKS
the adapter for the channel, and `contract._grade_framework_limit` refuses the
N/A unless the adapter emits its documented refusal **and** delivers nothing by
that channel. An adapter that grows the capability stops being excused.

### The journey axis (J1)

C1–C19, S1 and D1 all grade **one adapter**, handed a `Ctx` by a driver that already
knows the agent's name, already holds the skills, and never once runs the
product's own entry point. J1 grades what a user actually does:

```
an agent exists on the platform, with a prompt somebody typed and skills somebody attached
   → decimalai init <name>            the REAL console entry point, as a subprocess
   → python agent.py                  the REAL generated source, under runpy, as __main__
   → the skill's knowledge is in the context the model is handed
```

It is hermetic for the same reason the rest of the tier is: the probe already
stands in for `api.decimal.ai`, so it was taught the three routes `decimalai
init` calls — `GET /api/v1/agents` (the unpaginated list it resolves the name
against), `…/{name}/skills` and `…/{name}/prompt` — and `journey.JourneyModel`
stands in for the provider the same way `drivers/_openai_wire.py` does, speaking
OpenAI's endpoints, Gemini's `:generateContent` and Anthropic's `/v1/messages`
(the generated file reaches it through `OPENAI_BASE_URL`, `GOOGLE_GEMINI_BASE_URL`
and `ANTHROPIC_BASE_URL`). No
backend, no key, no network, no cost. Verified: with every non-loopback route
pointed at a dead proxy, both cells still pass in the same time.

Five clauses, in the order a user meets them:

1. `decimalai init` exits 0 and makes all three platform calls, all accepted.
2. It wrote a non-empty file.
3. That file runs, reaches the model, and its own stdout carries the answer —
   which is what catches the template that emitted a bare chat model with no
   loop, where `run()` returned `""` on every call with no error anywhere.
4. **The agent's stored prompt reached the model.** The scaffold deliberately
   never copies the prompt text into the file, so the sentinel can only be there
   because the generated file read it at run time. A file that drops its
   `agent_config()` call still runs, still traces and still delivers skills — and
   fails only here.
5. **The skill's body sentinel reached the model.** A menu row cannot contain it,
   which is what tells "the skill was offered" from "the skill was readable".
   Plus one weak trailer: the run produced an accepted trace naming the agent,
   because "The trace appears at → …" is the last thing `decimalai init` prints.

The stub model's script is derived from the **request**, never from the
framework: if the request offers a `load_skill` tool and no body has come back
yet, it asks for one, otherwise it answers. langchain's adapter registers no such
tool and must deliver by injection; openai-agents' does and delivers through the
loop; neither is scripted for by name. A per-framework script would be a driver
artifact in the one cell that exists to be channel-agnostic.

**Which frameworks get a cell** is read off `decimalai/cli/scaffold.py`
directly — `SUPPORTED_FRAMEWORKS` today is langchain, openai-agents, pydantic-ai, adk,
anthropic, openai and google-genai (it was two until 2026-09-03; anthropic joined with its
0.23 template, openai and google-genai with their 0.25 ones; a doc test keeps this
sentence honest). The other four drivers are a
declared N/A whose reason is the SDK's own
`UNSCAFFOLDED_WITH_SEAM` / `NO_PROMPT_SEAM` classification, recomputed and
compared by `test_coverage.test_every_journey_na_is_declared_and_counted`. Write
a template and the exemption fails until the ledger line is deleted; the cell
starts being graded on the same commit.

**What it does not cover:** the model's *answer*. The model is a stub, so this
tier can prove the skill's body was in the context and can prove nothing about
whether a real model then used it. That needs a real model and belongs to
the live end-to-end tier that runs against a real backend and a real model.

### Nothing is skipped, and the holes are counted

Two ledgers, both in `na_ledger.py`, both compared to the computed set in both
directions by `test_coverage.py`:

* `DECLARED_NA` — every `driver:item` the drivers would grade N/A, with the flag
  granting it, plus `NA_BUDGET` as a number a reviewer sees move in a diff.
* `DECLARED_DELIVERY_NA` — the same for delivery channels.
* `DECLARED_JOURNEY_NA` — the same for frameworks `decimalai init` writes no file
  for. Unlike the other two, no line in it is this suite's judgement: the set is
  recomputed from the shipped scaffold ledger.

And every skip in the package goes through `na_ledger.skip_declared`, which
**fails** rather than skips when the key is not declared; the only exceptions are
the three `ENVIRONMENT_SKIPS` (the docs repo, the platform repo, an opt-in env
var), and `test_no_undeclared_skip_call_sites` fails on any new `pytest.skip`
that is neither. `pytest -q` printing `102 skipped` next to a green bar is read
by nobody, so a skip has to be one somebody declared.

`has_skills_rail` is additionally cross-checked against the SDK's *own* ledger of
seam-carrying frameworks — `decimalai/cli/scaffold.py`'s `SUPPORTED_FRAMEWORKS` /
`UNSCAFFOLDED_WITH_SEAM` / `NO_PROMPT_SEAM`. Two independent sources for the same
claim, one of them the code users actually run.

`known_delivery_failures.txt` is the delivery axis's debt ledger, with the same
contract as `known_failures.txt`: recorded once, self-cleaning (a listed cell
that starts passing fails the build), and never a pressure valve for a new red.

## Tiers

**Tier A (hermetic)** — the default, marker `conformance`. Stub model, probe
server, no keys, no backend. Runs everywhere, every commit.

**Tier B (live)** — marker `conformance_live`, excluded from the default run.
Real provider, real backend, **the same contract functions**. Not implemented
yet. The intended mechanism, so nobody forks the assertions to build it: give
`Probe` a `forward_to=<real backend base_url>` mode in which it records and
validates exactly as now and then *proxies* the request onward, returning the
real response. Tier B is then the same harness with a forwarding probe and
drivers that build a real model instead of a stub — `Ctx` already carries
`base_url` and `api_key`, so nothing else changes. Do **not** build Tier B by
reading traces back through `GET /api/v1/traces`; that grades what the backend
stored, not what the adapter sent, and the two differ exactly where the bugs
are.

## Version policy

The **pinned** lane is the gate; the **floating** lane is advisory. Both ride the
release tooling that already existed rather than growing a parallel copy. Nothing here is a second matrix, a second lockfile or a
second set of assertions.

| | Pinned lane | Floating lane |
|---|---|---|
| Runs in | `ci.yml`, every push and PR | `conformance-latest.yml`, nightly |
| Versions from | the SDK's declared floors (each the newest release when it was set) | newest, resolved live |
| Which frameworks | `conformance-tests` (openai 3) and `conformance-tests-openai2` (openai 2), one job each | the same two extras, every requirement floated to newest |
| A red row | **blocks the release** | opens an issue for that environment; blocks nothing |

The mechanism is one command. Both lanes shell
`pytest tests/conformance -m conformance` with `DECIMAL_TEST_ENV` set; the
floating lane upgrades every requirement of its environment's extras (floors kept
as lower bounds, so nothing resolves below one) before running the identical
phase. The tests do not know which lane they are in — the advisory/blocking
distinction is structural (the nightly is its own scheduled lane and was never a
PR check), not a flag the assertions read.

The floating matrix grew a second block for the frameworks that have a
conformance driver but no live-matrix lane (crewai, google-adk, llama-index-core,
pydantic-ai, anthropic, and the OpenInference instrumentors the OTel-routed
drivers read). Floating those is cheap precisely
because Tier A is hermetic — no model spend, no backend.

Two commands worth knowing:

```bash
# pinned, ~40s per environment, no key, no backend — "did I break an adapter?"
DECIMAL_TEST_ENV=openai3 python -m pytest tests/conformance -q -m conformance   # in .venv
DECIMAL_TEST_ENV=openai2 python -m pytest tests/conformance -q -m conformance   # in .venv-openai2

# floating: newest frameworks vs the contract, still no key and no backend
#   → the nightly `Conformance (latest frameworks)` workflow, or
#     workflow_dispatch it from the Actions tab
```

### Which versions we support, and why

**The newest release of each framework, and nothing older.** Every floor in
`pyproject.toml` is the version the unit suite and this matrix were run against
when it was set; there are no version checks, shims or fallbacks for earlier
releases. When a newer release passes, raise the floor to it.

Floors are claims we have RUN, not numbers we picked. Verify one by installing
exactly the floors (`uv pip install --resolution lowest-direct`) and running the
matrix in that environment — the suite makes this cheap. On 2026-10-14 every
extra was resolved with `uv pip compile pyproject.toml --extra <name>` on Python
3.10, 3.12 and 3.13, at both `highest` and `lowest-direct`, and the openai 2
matrix was run at exactly its floors.

Two traps a version range cannot express, both found by resolving and then
running:

- **A floor on one package can be falsified by a floor on another**, in a
  different extra. Always check what `decimalai[<extra>]` and `decimalai[all]`
  actually resolve to, not what the line says.
- **A cap is a guess about breakage that has not happened yet.** `openai<3`
  held users a minor behind on openai-agents for six weeks: openai-agents
  0.21.0 requires `openai>=3`, so our cap made it unreachable. Keep a cap only
  where you can name what it protects and when to review it. The conformance
  job is the better control, because it tests the thing the cap is guessing at.

Floors, per framework, as of 2026-10-14 — each the newest release that day:

| Framework | Floor | Env | Cap | Note |
|---|---|---|---|---|
| langchain-core | `>=1.6.10` | openai3 | none | Above both old special floors (the CVE-2026-44843 fix in 1.3.3, the py3.10 run-scope fix in 1.4.8), so one line holds on every Python. langchain and langgraph cap `<2` upstream. |
| langgraph | `>=1.2.15` | openai3 | none | Never imported by the SDK; the floor is a statement about what we test. |
| openai | `>=3.30.0` | openai3 | none | The provider SDK `init(openai=True)` instruments. A new minor almost weekly. |
| openai-agents | `>=0.23.1` | openai3 | none | Needs openai `>=3`. Minors are the breaking unit, every ~2.5 weeks. |
| pydantic-ai-slim | `>=2.56.0` | openai3 | none | Slim with `[openai,google,anthropic]`, not the `pydantic-ai` meta package: its `logfire` extra needs opentelemetry `>=1.44`, which google-adk's `<=1.42.1` rules out of `decimalai[all]`. Needs Python 3.11+. |
| claude-agent-sdk | `>=0.2.166` | openai3 | none | |
| anthropic (+ instrumentor) | `>=1.13.0` (`>=3.0.3`) | openai3 | none | The `<1.0.0` / `<2.0.0` caps were lifted together: this pair passes the whole anthropic column. |
| google-adk | `>=2.12.0` | both | none | Needs Python 3.11+, and caps opentelemetry at `<=1.42.1` — which is why `dev` floors opentelemetry-instrumentation at 0.63b1, not the newer 0.66b1. Its conformance driver needs litellm, so it is graded in openai2. |
| llama-index-core | `>=0.14.25` | both | none | |
| crewai | `>=1.15.27` | openai2 | none | Pins openai `<3`. Breaks in PATCH releases, so a major cap would protect little — the nightly floating lane is the control. |
| litellm | `>=1.105.0` | openai2 | none | Pins openai `<3`, so `evals` is left out of `decimalai[all]`. |
| llama-index-llms-openai | `>=0.8.3` | openai2 | none | Pins openai `<3`. |

Two consequences worth knowing. **Python 3.10:** google-adk 2.12 and
pydantic-ai-slim 2.56 need Python 3.11+, so on 3.10 `decimalai[adk]`,
`decimalai[pydantic-ai]`, `decimalai[all]` and both conformance extras do not
resolve — pip refuses loudly. The core package and every other extra still support
3.10. **`decimalai[all]` is not everything:** it is every runtime extra that
co-installs, i.e. the openai 3 world; `evals` needs a separate environment.

### When a new framework version breaks a row

1. The floating lane goes red and opens an issue. **The pinned gate stays
   green**, so releases are not blocked. This is the whole point of the split.
2. Read the nightly run's version diff (`changed` / `added` against the
   recorded baseline) to see which upstream release moved.
3. Decide which of two things is true:
   - **The adapter is wrong.** Fix `decimalai/<adapter>.py`. The row goes green
     in both lanes and nothing else changes.
   - **The new upstream behaviour is correct and ours was.** Record a new
     baseline, and raise the floor in `pyproject.toml` if the old version can
     no longer work.
4. Never make a red row green by editing the driver. A driver contains no
   assertions, so there is nothing in it to relax; if you find yourself wanting
   to, the change belongs in `contract.py` and applies to every framework.

If the pinned lane goes red instead, an adapter stopped satisfying the contract
at versions that used to work — that is a regression in this repo, not upstream,
and it blocks.

## Coverage guard (the anti-drift part)

`test_coverage.py` fails when the product advertises a framework that no driver
exercises. It reads three independent sources, so the guard cannot be defeated
by editing one file:

| Source | Where | Bites when the docs repo is absent? |
|---|---|---|
| the docs capability table | `https://docs.decimal.ai/sdk/python/frameworks`, vendored into `drivers.ADVERTISED_SNAPSHOT` | snapshot yes, re-derivation no |
| `decimalai.init()`'s framework flags | this repo | **yes** |
| the framework extras in `pyproject.toml` | this repo | **yes** |

Adding `init(haystack=True)`, or a `[haystack]` extra, or a capability-table row,
fails on the same commit that adds it. The failure message names the file to
create, the three lines to add and the two things not to do — because a guard
whose remedy takes twenty minutes to work out gets deleted.

Two more guards ride along: `test_every_driver_module_on_disk_is_registered`
(a driver file nobody runs reads like coverage and grades nothing) and
`test_no_driver_is_silently_unavailable` (opt-in via
`DECIMAL_CONFORMANCE_REQUIRE_ALL=1`; CI sets it after installing the frameworks).

**There is deliberately no debt ledger.** An earlier draft had a
`KNOWN_MISSING` set for frameworks whose driver "was not written yet". That
turns a hard guard into a formality — add the docs row, add the ledger line,
stay green — which is the exact outcome the guard exists to prevent. A framework
that genuinely cannot satisfy part of the contract declares those **items** N/A
in its driver's `Capabilities`, with a reason that is printed in the matrix. It
never opts out of having a driver.

## What v1 does not cover

Stated so nobody mistakes a green cell for a guarantee.

- **The `disk_sync` path.** `instrument()` resolves `disk_sync=False` when the
  skill loader is on, so the `skills` phase never exercises the disk mirror.
  C11 therefore grades the per-call-handler and rail paths but not
  `init(langchain=True)` with `skill_authority="harness"`, which writes
  `SKILL.md` files and `.decimal/skills.lock` into the cwd. Covering it needs a
  second process, because `instrument()` is process-wide and irreversible.
  Whether the eight native skill loaders (Claude Code, ADK, openai-agents,
  deepagents, Microsoft Agent Framework, Strands, pydantic-ai-harness, CrewAI)
  read the folders an install writes is a different question, about files rather
  than traces, and has its own suite: [`tests/native_loaders`](../native_loaders/README.md).
  Whether DecimalAI records those loads as activations on the wire, with the version
  the model received, is the **native column**, [`tests/native`](../native/README.md):
  one scenario and six items (NC1-NC6) per framework, graded against this suite's
  probe, but in a child process per framework and collected by default, so the floors
  jobs grade it at the frameworks' floor versions.
- **Structured-JSON previews.** C4 flags a preview that is a bare role name,
  empty, or an unambiguous Python repr (`<X object at 0x…>` / `Class(kwarg=…`).
  A preview that embeds a JSON blob still carries the text and is not flagged —
  a stricter bar than every incumbent adapter can meet turns C4 into noise.
- **Tool-call argument fidelity.** Nothing asserts that
  `llm_calls[].tool_calls[].args` is the argument dict the model produced. On
  LangChain it is currently `{"input": "{'query': '…'}"}` — the dict
  stringified under an invented key. Worth an item of its own; deliberately out
  of v1 scope. (Renumbered from "C13", which now names the activation item above.)
- **A tool result no model call carries.** C17 knows a tool ran from the model
  call that was given its result. A call the trace has as requested, with no
  such call after it, is accepted as requested: the program may have stopped
  there. Nor does C17 hold the result's FORM: on LangChain the result is the
  `ToolMessage` repr (`content='…' name='…' tool_call_id='…'`), which carries the text.
- **Second shapes nobody declared.** S1 grades the shapes drivers name. A
  framework's other documented entry points — streaming outside ADK, CrewAI and
  Anthropic, `Agent.kickoff()` on CrewAI outside a conversation, most async entry
  points — have no S1 cell until a driver declares one.
- **What the model DOES with a delivered skill.** C14, D1 and J1 all stop at the
  same line: the body was in the context the model was handed. The model here is
  a stub, so nothing in Tier A says a real one read it, followed it, or answered
  differently for having it. That question needs a real model and belongs to
  the live end-to-end tier that runs against a real backend and a real model.
- **The journey on a framework with no scaffold.** J1 only exists where
  `decimalai init` writes a file — seven frameworks today. The other four are a
  declared N/A, and the exemption is only as good as the day somebody writes
  their template.
- **The journey's own install set.** J1's langchain cell needs `langchain` and
  `langchain-openai` — the umbrella package and the provider binding, neither of
  which `decimalai[langchain]` pulls (that extra is `langchain-core` only). They
  come from `[dev]`, and both Tier A jobs install `[dev]` alongside
  `[conformance-tests]`, so the cell does run in CI. A job that installed
  `[conformance-tests]` *alone* would skip it — loudly under
  `DECIMAL_CONFORMANCE_REQUIRE_ALL=1`, silently without. If the extras are ever
  reorganised, `journey_requirements()` names exactly what is missing.
- **The parent link on adapters with no observer.** C16 is graded only where
  C15 is: on the four adapters that hand their caller a run (langchain, adk,
  crewai, and anthropic's `agent_config()`). The other five are N/A, and two of
  those carry a skills rail — a run on openai-agents or pydantic-ai wrapped in
  `decimalai.start_trace()` ships unlinked today, so a routed delivery is
  credited on both traces. Their N/A reasons say so, and giving either an
  `on_trace` turns both items on.
- **Exact token counts, cost, latency.** Tier B's job.
- **Cross-driver isolation.** Fixed: each driver's phases now run in their own
  process (see [One driver, one process](#one-driver-one-process)), so a late
  trace or a global instrumentor from one adapter can no longer reach another's
  probe. What remains is isolation *within* one driver's process, which is
  deliberate — C6, C7 and C9 exist to grade it.
- **This README does not carry the result matrix.** It would be stale within a
  week. Run the suite; the matrix it prints is the only authoritative one.
