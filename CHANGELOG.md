# Changelog

All notable changes to `decimalai` are documented here. This project follows
[Semantic Versioning](https://semver.org/); pre-1.0, minor releases add features
and patch releases are fixes.

## [Unreleased]

### Added

- `decimalai skills pull <slug> --version N` copies that published version instead of the latest, for
  reproducing a result or comparing two versions. Without `--version` it still pulls the latest, and the
  skill's `eval.yaml` test suite is now fetched at the same pinned version. When a version is pinned, the
  latest-only quality line (SkillScore) is left out, along with the registry's page slug it carried.

## [0.33.1] — 2027-01-01

### Fixed

- LangChain and LangGraph on Claude: streaming with a tool no longer prints `Error in CallbackHandler.on_llm_end
  callback: TypeError('sequence item 0: expected str instance, list found')`. It came whenever Claude asked for the
  tool without a word first. An agent's run was still saved, but a call to the model outside an agent was lost. Now
  that call is saved too, with its tokens.
- A run of Claude's Tool Runner that gave its answer is no longer shown as failed because Anthropic had lost the
  conversation on the way. Anthropic then answers 404, "No thread state was found for the requested
  `previous_message_id`", which can happen after any tool, quick or slow, and the Tool Runner sends the whole
  conversation again by itself. The same goes for the two other errors it recovers from in that way. The refused call
  is still shown as a failed step. A run that ends on such an error is still failed, and any other failed call counts
  as it did.
- `decimalai repair preview` now rejects `--sample-size` values outside 1–50 before contacting the API.

## [0.33.0] — 2026-12-31

**What you'll see after upgrading.** There is nothing you have to change. Runs are recorded more truly, so some
numbers move: a tool that hands its error to the model counts as failed, a CrewAI job started with `akickoff()` or
with streaming is one run, cached Claude calls through OpenRouter show fewer tokens and a lower cost, and the runs
of one chat go under one session.

One thing works differently with a Claude agent from `agent_config()`: `@file` and `/command` in a message are sent
as text, so a customer's message can't open a file. If you write such messages yourself, the entry under Fixed has
the switch that brings it back.

### Added

- A run in your terminal that opened a skill now ends with a line that says so. With an API key it links to the run:
  "my-agent used playwright-cli v6. See the run: …". Without one it links to the sign-up page, and comes when the next
  run starts or the program ends. The first run a program sends gets its link even if it used no skill. The line goes
  to stderr, and only on a terminal: not in CI, a notebook or pytest. `DECIMALAI_RUN_LINE=0` turns it off.
- You can score any run in your own code, because every integration can now give you the run's id. Pass a function as
  `on_trace=` to `instrument()` for the OpenAI Agents SDK, LlamaIndex, the Claude Agent SDK or `decimalai.otel`. It gets
  a copy of each finished run, as it already did elsewhere, before the run is sent. So keep its `id` there, and score the
  run after `decimalai.flush()`: `decimalai.eval(run_id, score=1.0, name="solved")`.
  A run made there inside `decimalai.start_trace()` is now filed as part of that one, as in the other integrations.
- `decimalai.evaluate(..., max_turns=30)` gives each case of an OpenAI Agents SDK agent that many turns. It was always
  the SDK's 10, so a case that needed more ended as an error.

### Changed

- When a streamed Chat Completions call ends without token counts, its run shows no tokens and no cost. The library now
  says so, once per process, with the fix: `stream_options={"include_usage": True}`. It said nothing.
- With an API key and no git repository, an agent isn't given the skills you add to its folder. Only the run that
  created the agent said so. An agent made before the skill was added, or on the website, ran without it and nothing
  told you. Now every run says which skills the agent lacks and what to do, and stops once it has them:
  run `git init` and then your program again, or run `decimalai skills add <name> --to-agent <agent>`.
  `decimalai skills add` and `decimalai skills status` say it too.
- `decimalai skills add` says when a skill is too long for any run to load: over 24,000 characters of instructions. It
  was added without a word, then the model saw it listed, asked for it and was refused every time. It is still added,
  and the exit code is the same. A program whose project has such a skill says so once, when it starts.
- An agent's first run says in one line that it was created and which skills it got, and a run without an API key says
  in its one line which folders in `.agents/skills` the agent doesn't use. Each took two lines.
- `decimalai skills add` ends with "Run your program again, and ask it:" and a question to try, when your code already
  calls `agent_config()`. It told you to install a package and set a key you were already using. The line about the
  tools a skill wanted to use without asking is shorter: "a coding agent asks you before it uses Bash".
- The question `decimalai skills add` suggests, from the skill's own tests, is a request someone would make when there
  is one ("Write a reply to…"), before a quiz about the skill's files. It is never a message from someone in danger, or
  a request the skill is there to turn down. It was the shortest test, whatever it said.
- `decimalai agents apply-pack` says "Writes version 4 on the agent's Versions page." and "✓ Applied the Support
  pack to order-support (version 4)", as the dashboard does now. It said "Config v4". Only the wording changed.
- The messages of one chat are kept together. A run now goes under its LangGraph `thread_id`, its OpenAI Agents SDK
  `RunConfig(group_id=...)` or its Google ADK session, as plain OpenAI and Anthropic runs already did with
  `conversation()`. A `session_id` you give the LangChain handler, or the `start_trace()` around the run, comes first.
  With `init(send_text=False)` DecimalAI gets a hash of the framework's id, since it can be an email address. The
  same goes for Pydantic AI's `conversation_id`, which was sent as it is.
- The built-in `latency` and `token_efficiency` checks use the dashboard's new limits: 1.0 up to 60 seconds for each
  model or tool call, and up to 100,000 tokens for each model call, otherwise 0.0. They fell to 0.0 at 10 seconds and
  5,000 tokens, which most agents with tools pass on a good run.

### Fixed

- When DecimalAI took a connection and never answered, an agent waited about 50 seconds to start, and then every run
  held its answer back for 35 seconds, or 95 with LangChain and `@decimalai.trace`. Now an agent with a prompt to go on
  with (a saved copy or your `fallback=`) waits 5 seconds to start. After that a run waits only now and then, for up to
  5 seconds, to see whether DecimalAI is back. On a slow connection runs are still sent, in the background.
- An agent whose saved prompt can't be read because DecimalAI is overloaded (HTTP 429) or down behind Cloudflare
  (HTTP 521 and the like) uses its saved copy or `fallback=`, as it does for any other outage. It stopped.
- `decimalai skills add` for a skill you wrote now writes the lock file too. `sandbox_skills()`, `deepagents.skills()`
  and the other loaders stopped with `SkillsNotInstalledError` until you ran `decimalai skills install`.
- `decimalai skills add` checks that it can write to `.agents` before it downloads anything. When a coding tool's
  sandbox blocks the folder, as Codex's does, it says so, and to approve running the command outside the sandbox. It
  blamed the disk, after the download.
- A skill listed in `.decimal/skills.toml` whose files are missing is named at each run without an API key, with the
  command that restores it. The agent ran without the skill and said nothing.
- With an API key, in a project whose files can't be written, as in many containers, a run gave its agent the project's
  skills and then printed a Python traceback. It now prints one line: what the agent got, and how to have it recorded.
  Every start copied the skills again, so one you had taken off the agent in the app came back. A start now asks
  DecimalAI what the agent has, copies nothing when the agent has any of them, and names the ones it lacks.
- `decimalai skills remove` for a skill that `skills add` put on an agent says which agent has it and where to
  take it off: the address of the agent's page, and what to choose there. It said only that the skill is not in
  `.decimal/skills.toml`.
- `decimalai skills pull` prints the address of the skill's page. For a skill named `owner/name` it printed one that
  doesn't exist.
- CrewAI on an OpenAI model: since 0.32.0 each run showed a model call that never happened. It was CrewAI's free check
  of how long the prompt is. Only calls a model answered, or failed to answer, are model calls now.
- An OpenAI moderation check or text-to-speech request made inside a run counted as a model call too, since 0.32.0.
  Made before the answer, it became the model in the agent's version, and the run's question was stored as JSON.
- The README said publishing a skill needs a paid plan. It is free on every plan.
- Commands in the README run as they are when you paste them. Many ended in a `# comment`, which a Mac's shell passes
  to the command.
- `decimalai eval push` validates scores before creating a client, so malformed or missing scores are
  reported even without an API key.
- Google ADK with streaming (`StreamingMode.SSE`): a run was saved with only the first word of its answer, no tokens and
  no cost. It now has the whole answer and its tokens. When your program stops reading an answer halfway, the run keeps
  the part that was read and no tokens, since the model hadn't counted them. On google-adk 2.17 such a run also counted
  as failed; it no longer does.
- LangChain and Google ADK: the part of a prompt that OpenAI or Gemini read from its cache is recorded, as it was for
  Claude. It costs a fraction of the price, so a long prompt sent again looked several times dearer than it was.
- CrewAI: one job is one run, however you start it. `akickoff()`, on a crew or an agent, was saved as a run for each
  model call, with no crew or agent in them. `Crew(stream=True)` was saved twice, once with nothing in it. An agent's
  `kickoff()` inside an event loop had both faults. All of them now leave the run that `kickoff()` does.
- CrewAI: a crew started with `kickoff_async()` and no inputs showed `{}` as its question. It shows what its first task
  asked, as with `kickoff()`.
- CrewAI on Claude: `pip install "crewai[anthropic]"` installs an `anthropic` package too old to be recorded, so runs
  were saved without their model calls, tokens and cost. The warning now names the fix: `pip install -U anthropic`.
- An agent you write as a loop on OpenAI's, Anthropic's or Gemini's client has its own tools on its run. The run showed the
  model's calls alone, also when a tool had broken. Each tool is now a step with what it was given, what it gave back
  and whether it failed, read from the loop's next request, so there is nothing to add to your code. OpenAI and
  Gemini have no field for a failure: a result that starts with `Error:`, an exception's name or `{"error": …}` counts as one.
- A long conversation keeps its question, its answer, its tokens and its cost. OpenTelemetry drops what doesn't fit in
  128 fields of a model call, and a loop of ten tool calls on Claude was enough to lose the end of it. If your
  program sets up OpenTelemetry itself, that limit is yours, and stays. The first run that hits it now prints a line
  with the fix: start your program with `OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT=10000`.
- A run too large for DecimalAI to take, such as a loop of a hundred tool calls with long results, is stored without
  the input of its oldest model calls, and a line says so. The whole run was refused, and lost.
- `decimalai.log_tool_call()` no longer stops an agent's program with "No active trace". In an agent you write as a loop
  on OpenAI's, Anthropic's or Gemini's client it adds the tool to the run. In a tool that a framework calls (LangChain,
  the OpenAI Agents SDK, Google ADK, LlamaIndex, Pydantic AI, CrewAI, the Claude Agent SDK), which is on the run already,
  it adds nothing and says so once. On CrewAI and the Claude Agent SDK the program went on, and the model was told that
  the tool had broken. Called where no run is open, it raises as before.
- A tool that fails and hands its error to the model, instead of raising it, shows as failed on the run. It read as a
  success, so a tool that broke on every call looked fine. That covers `handle_tool_error` and `ToolMessage(status="error")`
  in LangChain, `{"status": "error", "error_message": …}` and `{"error": …}` in Google ADK, `function_tool(timeout=…)` in
  the OpenAI Agents SDK, and any failed tool of a LlamaIndex agent. The run itself is still a success when it answered.
  An ADK tool that is waiting for a person's approval hasn't failed.
- Claude Agent SDK: a customer's message can no longer put a file from your machine in the prompt. Claude Code reads
  `@.env` in a message as "attach this file", with `tools=[]` and no settings too, and a leading `/word` as a command.
  With `agent_config()`, the message now reaches the model as it was written. Two smaller things go with it:
  `@agent-name` in a message no longer tells the model to use that sub-agent, and Claude Code's note of how many tokens
  are left isn't added to the message. For messages you write yourself,
  `run.query(options=options, verbatim_prompts=False)` brings all of it back. If you call the SDK's own `query()`, set
  `ClaudeAgentOptions(verbatim_prompts=True)`: DecimalAI doesn't change calls it only records.
- Pydantic AI on Claude: a run's full timeline showed each model call twice, one inside the other. It shows it once.
  The number of calls, the tokens and the cost were right already.
- A NUL character (`\x00`) in a run's text no longer loses the run. A tool that reads a binary file can return one, and
  DecimalAI refused the whole run, or left it out of a batch without an error. The character is taken out before the
  run is sent, and also from a score's reason.
- `agent_config()` with a misspelt name and no `fallback=` ran the agent with no prompt, and nothing told you: a name
  DecimalAI hasn't seen is a new agent. It still is, and a line now says the name is new and has no saved prompt.
- Claude through OpenRouter, with OpenAI's client, the OpenAI Agents SDK or Pydantic AI: the part of a prompt read from
  the cache was counted twice, so a run with a long cached prompt showed about twice its tokens and many times its cost.
  Every integration now knows a Claude call by the model's name, however Bedrock, Vertex, LiteLLM or a router writes
  it, and keeps the cached part apart from the input. The OpenAI Agents SDK's runs on Claude also record cache writes.
- Another maker's model called through Anthropic's API keeps its cached tokens. They were missing from the run's total.

## [0.32.0] — 2026-12-26

**What you'll see after upgrading.** Most agents get one new version, because a version now records more of the
agent: what each tool says it does, the model your code asks for, and the tools of the agents it can hand over to.
There is nothing to act on, unless you trace by hand (`start_trace()`, `@decimalai.trace`): declare the agent's tools,
with `@decimalai.tool` on each or with `register_manifest()`, or a tool you remove goes unnoticed, because the runs only
show the tools they called.

From then on runs are recorded more truly, so some numbers move: fewer runs count as failed, failed runs give their
reason, Claude runs with sub-agents show more tokens, plain LangChain chains show their full duration, and runs made
in CI no longer count as real ones.

### Changed

- A version of an agent now holds what each tool says it does and the fields it takes, not only a
  fingerprint of them. DecimalAI can then say which field was renamed, added or removed, and offer to
  repair older runs; before, every change to a tool read "traces will break". After upgrading, most
  agents get one new version, with nothing to act on. A default written in a `@decimalai.tool` function
  that isn't a number or a switch is sent as a fingerprint, since only your code knows it. With
  `init(send_text=False)`, names, types and required fields are sent and the wording is not.
- `decimalai.init()` no longer stops your program when DecimalAI can't be reached. It logs a warning with the address,
  and your program goes on. Its runs are held in memory and sent once DecimalAI answers; what can't be sent before the
  program ends is lost. Up to 0.31 it raised `DecimalConfigError`, so an outage of ours kept a restarted agent down.
  A key that is refused still raises.
- A run recorded in CI (`CI=true`, as GitHub Actions, GitLab, CircleCI, Travis, Buildkite and Bitbucket set it) is marked
  as a test. DecimalAI leaves test runs out of an agent's numbers and alarms once the agent has real ones. If a
  CI job is where your agent really runs, such as a scheduled GitHub Actions workflow, set `CI: "false"` for that step.
- OpenAI Agents: `RunConfig(trace_include_sensitive_data=False)`, or `OPENAI_AGENTS_TRACE_INCLUDE_SENSITIVE_DATA=false`,
  now keeps a run's texts out of DecimalAI too. Its question and instructions were sent all the same, and the question
  was used to rank the agent's skills. Such a run keeps its timings, tools, skills and token counts, and gets the
  agent's whole skill list instead of one ranked on the question. The agent's version still holds its prompt;
  `init(send_text=False)` leaves that out as well.

### Fixed

- An agent without any skills was told about skills all the same: its instructions ended in an "Available Skills"
  table with no rows and a line to call `load_skill`, a tool the run doesn't have. Now nothing is added.
- `check_agent.py`, in a project made by `decimalai starter`, stopped with "Skill not found" once a skill on the agent
  was turned off. It now checks the agent with the skills it gets.
- `decimalai skills sync .`, run twice after a skill was edited both here and in DecimalAI, put your replaced
  text back over your colleague's: the second run took the backup in `.decimal/` for a skill of yours. The same
  happened with `skills sync` in your home folder. Backups are now left out.
- `decimalai skills sync --no-apply-pulls` left your file alone, but the next plain sync then put it over your colleague's
  newer text. That sync now takes DecimalAI's copy and saves yours first, as it always said it would. If your file
  can't be saved to `.decimal/backup/`, it is no longer overwritten.
- `decimalai skills sync` now says which files, test cases and details didn't go up, and why. It said nothing.
  A sync that changed only those reads "updated" instead of "metadata".
- `decimalai skills sync` names the files it leaves behind and why: one in a folder inside `references/`, one that
  isn't UTF-8 text, one over 500 KB, and one outside the four folders that `SKILL.md` points at. It said nothing,
  and agents were pointed at files they don't have.
- `decimalai skills sync` sent nothing at all when one skill was refused, for example for its name. It now names
  the file and the reason, sends the others, and exits 1. Two files that give one skill different texts are both
  left out and named: each run used to put one over the other. A file that isn't UTF-8 is named and skipped,
  where `sync`, `status`, `scan` and `benchmark` ended in a traceback.
- A key copied with a space or a line break around it works on the command line too, as it did in `init()`.
  A key holding a character no key has, such as a curly quote, is refused with a sentence that doesn't repeat it;
  it was a traceback that did.
- A request DecimalAI refuses now says which field and why ("limit: Input should be less than or equal to 100"),
  in the command line's sentence and in `DecimalAPIError`. It was only "Request validation failed".
- `decimalai init` said "Test trace sent successfully" also when it wasn't stored. It now waits for the answer
  and gives the reason.
- `decimalai eval push --score` with no number, no name, or `nan` is a usage error with an example. It was a
  traceback, or sent as it was.
- `decimalai datasets build` that finds no runs said "Built version …: 0 rows". It now says that nothing was built and
  that the current version stays, and exits 1. `datasets export -o` makes the folder it is told to write
  in, and ends the file with a line break.
- `replay.run()`, `replay.run_sessions()` and `decimalai replay run` could compare a replay with a customer's run that
  your live agent recorded at the same moment. They now take the run your own process sent.
- `decimalai replay run` printed a replay that scored "fail" with a ✓, counted no failure and exited 0. It now counts as
  failed, and the command exits 1.
- `decimalai replay run` counted a task as completed when your agent recorded no run for it. That is now a failure that
  says so, and the command waits until the run has been sent before it looks for it. A wrong `--agent-fn` gets a
  sentence instead of a traceback.
- `decimalai repair preview` said "7 eligible" for the runs it had looked at. It now says how many of them can be
  repaired. `decimalai compat-check` prints the repair command with the two versions filled in.
- `decimalai traces import` gave up on a big file after 30 seconds while DecimalAI went on storing it, and a
  second try stored rows without an id twice. It now sends 250 at a time, and says from which row on nothing
  was sent when it can't go on. It names each row that failed, with the reason, and the runs that were already
  there. A file that isn't UTF-8 or isn't valid JSON gets a sentence instead of a traceback.
- `decimalai skills benchmark` on a skill with no test cases printed "✓ 0/0 passed · verdict: fail". It
  now says that nothing was tested, and where to write test cases. It also rounds a half up, as the
  skill's page does: 5 of 8 cases read 62% in the terminal and 63% on the page.
- A check that returned NaN, as dividing by an empty total with numpy does, was recorded as 100%, passed.
  It now records no score, and the log names the check. The same for an infinite score.
- The pull-request check, set up as the guide says (`flush_manifest_for_ci(chain=agent)`), failed pull
  requests that changed nothing: CI recorded a LangChain agent's tools and neither its model nor its
  prompt, and its runs recorded something else again. Both sides now describe the agent the same way.
  What can't be read from the agent, such as a prompt written while it runs, is left out, and the step
  says which argument to pass for it.
- The pull-request check said "skill removed" about every pull request of an agent traced with
  `start_trace()` or `decimalai.otel.instrument()` in a project that holds skill files. The step in CI
  now says which kinds of parts it wasn't given, and the check calls none of those removed. Pass
  `skills=decimalai.skills.discover_skills()` to have the skills compared too.
- The pull-request check's step (`DECIMALAI_MODE=manifest_only`) could change the live agent before anybody
  merged the pull request. An app that uploads its skills as it starts (`instrument(skill_dirs=...)` or
  `disk_sync=True`, and `agent_config()` in a project whose `.decimal/link.toml` isn't committed) did so in
  that step too: the live agent then used the pull request's text of a skill, or got its new one. The step
  now registers the version and nothing else.
- When DecimalAI was down, the pull-request check failed the job at `flush_manifest_for_ci()`, before the
  Action could say "check did not run" and pass, which is what it does unless you set `on-error: fail`.
  The step now tries for about a minute, then logs an error and lets the job go on to the check. A wrong
  key or a used-up plan still fails it at once.
- An unchanged agent got a new version each time a run called other tools (LangChain, OpenAI, Pydantic
  AI, and `start_trace()`), so its history was full of changes nobody made. A version now holds the
  tools the model is offered. `start_trace()` only sees the tools a run calls: it adds them up, and
  `@decimalai.tool` declares them from the start.
- OpenTelemetry, Pydantic AI, the Anthropic client's tool runner and CrewAI: a tool's step in a run goes by
  the tool's own name (`refund`). It was called `execute_tool refund` or `refund.run`, so a pull request
  that removed the tool could be told that no run had used it. LangGraph's own `tools` steps are no longer
  listed as tools.
- OpenAI, Anthropic and Gemini clients, and CrewAI: a version names the model your code asks for
  (`gpt-4o-mini`). It named the dated build the provider answered with (`gpt-4o-mini-2024-07-18`), so an
  unchanged pull request read "model version bump", and a build the provider swapped looked like a change
  of yours. A run still names the build that answered it. After upgrading you may see that change once;
  an Azure deployment goes by its deployment name from then on.
- LangGraph: a graph of several agents, such as a router and its specialists, got a new version each
  time another one of them answered. It settles on one version now, which holds the tools of all of
  them.
- LangChain and LangGraph: what your agent asks a model on the side, such as a first step that sorts
  the question, a chain inside a tool or a middleware that sums up, could stand in the agent's version
  in place of its own model and prompt.
- LangChain and LangGraph: a run whose agent asks an `agent_config()` agent through a tool was filed
  under the agent it asked. It is filed under the agent that started it.
- OpenAI Agents SDK: a run whose agent asks another one (`agent.as_tool()`, or a guardrail that is an
  agent) was mixed up with it. Unless you had named the agent, the run was filed under the helper. A
  guardrail's verdict could be stored as the answer your customer got, a helper's failure the agent got
  over marked the run as failed, and the helper's tools were listed as the agent's own. A run now belongs
  to the agent that started it, with that agent's question, answer, model and tools. An agent it hands
  the conversation to still gives the answer. Runs stored before stay as they are.
- OpenAI Agents SDK: an agent that can hand over to others lists their tools from its first run on. It got
  a new version whenever a conversation was handed to another one of them.
- A run counted as failed when a tool had failed on the way, though the agent got over it and answered
  (OpenTelemetry, with Pydantic AI and CrewAI; LangChain; LlamaIndex; Google ADK). Such runs raised the error
  rate and never became training data. A run now fails when it ends without an answer. A failure of the
  agent's own model still counts, also when the model was asked again.
- A run that failed says what it was asked and why it failed, and has no answer. Depending on the framework,
  one of these was missing, or the error text or an earlier step's output stood as the answer. A call to
  OpenAI that failed wasn't recorded at all, so its run went under a version without a model. One gap is left:
  the OpenAI Agents SDK with tracing only, whose Responses model doesn't record what a failed call was asked.
- Pydantic AI, CrewAI and LlamaIndex: when the agent has another one check the question or the answer, that
  one's question, verdict and model could be stored as the run's.
- Google ADK: an agent offered as a tool (`AgentTool`) has a run of its own. It was filed under the agent that
  asked when the plugin had a name, and not linked to that agent's run when it had none. It goes by its own
  name now, as a child of the run that asked.
- Claude Agent SDK: a run whose agent leaves something running in the background, as Claude Code does with a
  sub-agent unless told to wait, was stored with what the agent said meanwhile ("I have asked, one moment.")
  and without its later answer. Such a run is sent when its stream ends, with the last answer. A sub-agent's
  calls go under the sub-agent's name, with the conversation it had, and what it wrote counts in the run's
  tokens. A request the API refused was stored as a good answer by a model called `<synthetic>`; it is a
  failed call.
- Claude Agent SDK: with `init(claude_agent_sdk=True)`, a `query()` you also give to `trace_stream()`, or start
  with `traced_query()`, was sent as two runs. It is one, under the name you give.
- LlamaIndex agents: a run holds what the agent was asked. It held the workflow's own state. Each model call is
  counted once, an answer over 300 characters is kept whole, and a run no longer logs two warnings.
- LangChain chains that are no agent, such as `prompt | model`: the answer was stored as the raw message, and
  one of plain text in quotes, with each line break as `\n`. The question of `model | parser` was what the model
  had answered, that of a streamed chain `{"input": ""}`, and such a run began only after the model had
  answered. A run now says what the chain was called with, when, and what it returned as text. A question given
  as `("user", "...")` or as a plain text is stored as its text.
- CrewAI: the answer was the start of the crew's whole result as JSON. It is what the crew answered, in full.
- `init(openai=True)`, `init(anthropic=True)` and `init(google=True)`: a run that is one call to the model shows
  what the person asked. It showed the start of your system prompt.
- An agent whose framework doesn't show everything was told that parts of it had been removed or added
  though nobody had touched it. An agent traced by hand read "tool removed, traces will break" when it was
  started again and called another tool first, and Pydantic AI's read "prompt added" on every pull
  request. A version now says which kinds of parts its runs can't show in full, and DecimalAI compares
  only what both versions would have shown. To have the rest compared, pass it to `register_manifest()`
  where your agent starts.
- LangChain and LangGraph: changing the answer's format (`response_format=`, `with_structured_output()`)
  makes a new version whichever way the model is asked for it. OpenAI's default way and Claude's went
  unnoticed.
- An MCP server that the provider calls for you is listed by its own name (`mcp:github`), so swapping it
  for another, or adding one, is a new version. The OpenAI Agents SDK's went by `hosted_mcp`, whichever
  server it was: with `instrument(agent=...)`, the first version after upgrading shows that one tool
  replaced by the server's name.
- `register_manifest()`: a version you register is a contract, and runs that use a tool or a model it
  doesn't list are flagged. No run ever was, because an agent's first run replaced the version you
  registered with one of its own, and the sub-agents and tool fields you had declared went with it. The
  agent's runs go under your version now. Each kind of part you pass counts as you passed it. What you
  leave out is filled in from what the runs show, and nothing is held to that. Call it in the program
  that runs the agent. `flush_manifest_for_ci()` includes what your app declares.
- `start_trace()` with several agents in one program, such as a parent and its child: from the second
  round on, each agent's runs were filed under another agent's version.
- If DecimalAI could not take an agent's new version for a moment, waiting runs could be lost, and the
  runs of an agent that uses two models in turns could be filed under the wrong model's version. Each
  run now waits for its own version. One that DecimalAI will never take, such as a version over the
  plan's limit, no longer holds up every other run for up to a minute each.
- Google ADK and LlamaIndex: when an agent went back to a model it had used before, its runs stayed
  filed under the other model's version.
- `init(send_text=False)` still sent the wording of tools, skills, guardrails, model settings and
  answer formats with each version, and the answer format's wording with each run. Only names, types and
  fingerprints go now.
- A tool whose inputs can't be described, such as one that takes a function, no longer stops
  `flush_manifest_for_ci()`.
- LangChain and LangGraph with a model that thinks before it answers, such as Claude Haiku 5.5:
  a run's recorded answer was the start of the thinking block's signature, with the reply cut
  off, and evaluators graded that. The reply is recorded now, without the thinking. A question
  that comes after an attached photo is recorded too.
- OpenTelemetry: a model's reasoning text is no longer recorded as the start of its answer.
- `decimalai init --framework langchain`: the generated `run()` returned such a model's answer as
  a raw list of blocks. It returns the text. In a file you already generated, change
  `state["messages"][-1].content` to `state["messages"][-1].text`.
- Setting `DECIMAL_API_KEY` in a project outside a git repository: the new agent is not given the
  skills `.decimal/skills.toml` lists (that needs a repository), and the first run now says so and
  how to add them. They used to vanish without a word.
- When DecimalAI doesn't take a skill you wrote, the first run with a key says why. It said "upload
  failed". And a skill deleted on DecimalAI can't be restored there: `decimalai skills add` now says
  to create one with its name.
- The next command that `decimalai agents create`, `agents apply-pack` and `init` print holds an agent's name in quotes
  where it needs them (`decimalai init 'Help Desk'`).
- `decimalai skills install` no longer ends with "every skill matches the lock" after saying it
  left an edited one alone.

## [0.31.0] — 2026-12-20

### Added

- `decimalai skills add <skill> --files` writes a skill into a project that is connected to
  DecimalAI: its folder in `.agents/skills/`, which Cursor, Codex, Copilot and Claude Code
  (`claude --plugin-dir .agents`) read, and its entries in `.decimal/skills.toml` and
  `.decimal/skills.lock`. It uses your API key, so your organization's private skills are
  found. Once a project was connected (it has `.decimal/link.toml`), `skills add` only added
  the skill to the agent on DecimalAI and wrote no files, so the one way to get a team's
  private skill into those tools was an undocumented Python call. `--files` changes no agent on
  DecimalAI unless `--to-agent` is given too; with it, the command does both.
- In a connected project, `skills add --files` also records the skill in `.decimal/link.toml`,
  in a new `[files_only]` table, as one for coding tools. The agent's `agent_config()` starts
  don't compare these skills with the agent, so they no longer say `.decimal/skills.toml` lists
  a skill the agent was not given: advice that, followed, gave the production agent a skill
  meant for coding tools. An agent that connects later isn't given them either, and its first
  run names the ones it left out; `--to-agent` gives one to the agent it names. `skills remove` takes the skill out of the table. Commit
  `link.toml` with the skill. A decimalai older than this one that rewrites `link.toml` (a new
  agent's first keyed run, or `skills add` or `skills sync` to an agent) drops the table, and
  the message comes back until `skills add <skill> --files` is run again.

### Changed

- Traces waiting to be sent are capped at 1,000. If DecimalAI can't be reached for long enough
  to fill that, new traces are dropped instead of being held in memory without limit:
  `decimalai.export_status().dropped` counts them, and a warning is logged when drops start and
  every 100 drops after. Set `DECIMAL_MAX_EXPORT_QUEUE_SIZE` to change the cap.

### Fixed

- `decimalai skills remove` in a connected project says an agent keeps the skill on DecimalAI
  only when that agent was given it. It said so for every agent of the project, including ones
  that never had the skill.
- `decimalai skills add` with a name no registry skill matches now points to
  `decimalai skills search <words>`. Its hint used to name only `decimalai skills list`, which
  needs an API key, so someone trying DecimalAI without an account was sent to a dead end.
- A run with no API key that loads a skill through Microsoft Agent Framework's or Strands' own
  loader no longer warns that "the activation is dropped". Without a key nothing is traced, so
  there was nothing to fix, and the warning's advice needed a key.

## [0.30.0] — 2026-12-17

### Added

For an agent that reads private text, such as a filing reader or a contract reviewer, whose
"message" is the document itself. Until now such an app had to write its own API client:
every run was ranked on its message, which sent the document to DecimalAI, the model spent a
turn choosing a skill, traces carried every prompt and answer, and a process that couldn't
reach DecimalAI ran on its `fallback=` text with no skills.

- `support.run(message, skills=["read-10-k"])` picks a run's skills in code, on
  `decimalai.agent_config` and `decimalai.anthropic.agent_config`. The named skills' full
  text, at the version pinned on the agent, follows the prompt in the run's instructions. The
  run is not ranked, so its message is sent nowhere, and it gets no `load_skill` tool
  (`run.tool_spec` is `None`; `run.tools` is empty). Its record counts the skills as delivered,
  with their versions. A name DecimalAI has no skill by raises `ValueError` before any model
  call; a skill it can't serve right now leaves the run without it, and the record says so
  (`on_unavailable="fail"` raises instead). `[]` is a run with no skills.
- `decimalai.init(send_text=False)`, or `DECIMALAI_SEND_TEXT=0`: nothing a person or a model
  wrote leaves the process. Traces keep their timings, token counts, models, tool names, scores,
  prompt versions and skill versions, and lose every message, completion, preview, tool input
  and output and error message; a manifest keeps each prompt's hash and not its text; and runs
  are ranked without their message, so each gets the agent's whole skill list. Traces in the
  process (`on_trace` observers, local evaluators) keep their text. Calls that exist to send
  text, such as `SkillRouter.smart_route(query)`, dataset uploads and trace imports, still do.
- `saved = support.snapshot()` and `agent_config(name, last_known=saved)`: keep the last
  version DecimalAI served, and run on it when DecimalAI can't be read. `snapshot()` reads the
  agent's prompt, skill list and every listed skill's text from DecimalAI now and returns them
  as JSON-ready data for the app to store (its own database, say, so backups carry it). A
  config given `last_known=` runs on that copy (prompt, skill list and skill text) when
  DecimalAI is unreachable as it starts, or when no API key is set (instead of raising
  `DecimalConfigError` in a connected project). With a key it goes back to DecimalAI once a
  background read succeeds, about once a minute. `prompt_source` says
  `"decimalai (last known)"` meanwhile. A key DecimalAI rejects still stops the agent. An agent
  DecimalAI says no longer exists doesn't use the copy either: it is created again without a
  prompt, and runs on the `fallback=` text if one was given (`prompt_source`
  `"fallback (none saved)"`). A run that names its skills takes any skill DecimalAI can't serve
  at that moment from the copy too. `decimalai.agent_config` and
  `decimalai.anthropic.agent_config` take it.

### Fixed

- `decimalai skills benchmark` lists each failing case by the name its author gave it in
  eval.yaml, as in `✗ csv_export  outcome=fail_kept`. It printed the first 12 characters of the
  case's ID instead (`✗ a35ffc80-9d3`), so a reader couldn't tell which case failed without
  opening the report. A case with no name still shows its ID.
- **Claude Agent SDK: skills keep their version in traces on newer Claude Code.** Claude Code
  fills a skill's placeholders (`$0`, `$1`, ..., `$ARGUMENTS`) before the model reads it, and
  DecimalAI redoes that fill on the installed version to check which version was loaded. The
  Claude Code bundled with claude-agent-sdk 0.2.195 (the change came in one of 0.2.192 to
  0.2.195) fills differently. It fills only `$0` to `$9`, and leaves a price as written:
  `$12`, `$1.50`, `$1,000`, `US$1`. It also splits the arguments on spaces instead of reading
  them as a shell command, so `customer's order is late` is now four words, not one. A skill
  whose text has a price or a numbered placeholder was then reported by name but without its
  version. DecimalAI now tries the old and the new rules, and still names a version only when
  the result is the delivered text byte for byte, never a guess. Checked against both: the
  earlier recording from claude-agent-sdk 0.2.166, and a new one from 0.2.195 of 374 argument
  strings and 24 skill texts.

## [0.29.8] — 2026-12-10

### Fixed

- `decimalai skills push` says plainly when a skill changed nothing. When every case in the
  pushed result passed both with and without the skill, a line under "verdict: pass" reads
  "No gain — every case also passed without the skill, so the model already does this", with
  the extra tokens the skill cost. The verdict only means every case passed with the skill, so a
  skill the model doesn't need looked like a success. The local runner (`skillevaluation`)
  prints the same line from its next release.

- `decimalai skills benchmark` no longer says a run failed when it is still going. The hosted
  run answers only when it has finished, about 80 s for ten cases, and the command gave up after
  30 s with "✗ Benchmark failed: The read operation timed out". The run carried on, finished and
  counted against the month's runs, so anyone who believed the message paid for a second run,
  and a CI job running the command failed.
  - The command now waits up to two minutes for the answer.
  - If the connection closes first (a timeout, or the `524` that ends any request to
    api.decimal.ai after 100 s), it follows the run on DecimalAI and prints its result when the
    run finishes, as it would have.
  - If the run can't be found or hasn't finished after 20 minutes, it says where to look and
    exits 1, without suggesting another run.

- The report link that `skills benchmark` and `skills push` print opens the skill's page at the
  address DecimalAI gives for it, instead of one built from the skill's name, which isn't always
  its address. `skills search` now says a skill's page is at `<slug>`, not `<name>`.

## [0.29.7] — 2026-12-09

### Fixed
- Route read (`GET`), `remove_evaluator` (`DELETE`), and read-only `repair_preview` (`POST`, `idempotent=True`) helpers in `DecimalAIClient` through `_request_with_retry()` and percent-encode remaining dynamic `/api/v1/` path segments.
- Bound SIGTERM drain safely outside lock/HTTP I/O in the signal handler, make `init(verify=True)` atomic while closing replaced HTTP clients, lock `BackgroundSender._ensure_executor()`, re-queue timed-out flush futures, and cap `Retry-After` waits.
- Support PEP 604 `X | None` union annotations in `@decimalai.tool`, honor `DECIMALAI_BASE_URL` consistently, and warn on unrecognized `DECIMAL_AUTO_TRACE` values.
- Tutorial notebooks send the day's customers one at a time.

## [0.29.6] — 2026-12-07

### Fixed

- CrewAI 1.15.48 and newer: a skill the model loads with CrewAI's `load_skill` tool is recorded
  in the trace when the model asks for the skill's `SKILL.md` file
  (`load_skill(skill_name=..., file="SKILL.md")`). CrewAI 1.15.48 added the `file` argument,
  and Claude models often use it this way. The model got the skill's instructions, but the
  trace showed no skill loaded, so the skill's page and Traces under-counted its use. Now the
  load is credited to the installed version the model read. A load of any other file of the
  skill is still not counted as loading the skill.

## [0.29.5] — 2026-12-04

### Fixed

- A read now rides out Cloudflare failing to reach DecimalAI, instead of failing. That covers
  `agent_config()`'s prompt read, `verify_auth()` and the other reads sent through the client's
  retry ladder.
  - Cloudflare's `520`, `522` and `524` are asked again on the same ladder as `502`/`503`/`504`.
  - A timeout, or a connection dropped before the reply, is asked again up to twice.
  - Each try waits at most 15 s instead of the client's 30 s.
  - The last failure raises the same error as before.

  Writes still get the error at once, because a `520` or `524` can follow a write that was
  applied. The exception is calls already safe to replay, such as trace ingest, which are asked
  again on a `520`/`522`/`524`.
- CrewAI 1.15.48 and newer: a skill that CrewAI's own `load_skill` tool loads is named by its
  installed version again. CrewAI now lists the skill's files after its instructions, and that
  list was read as part of the instructions, so the trace named the skill with no version.

## [0.29.4] — 2026-11-28

### Changed

- The README's registry examples, the help for `decimalai skills add` and `skills pull`, and the
  `SkillRouter.fork()` and `preview()` docstrings use `playwright-cli`. They named `pdf`, which the
  public registry no longer has, so copying one failed. Only the examples changed.

## [0.29.3] — 2026-11-27

### Added

- `decimalai.claude_agent_sdk.agent_config()` warns once per agent when the run's
  `ClaudeAgentOptions` has no `tools=`. That default gives the model Claude Code's own tools,
  Bash and file editing among them, so an agent moved here from another framework could run
  shell commands with nothing in its code saying so. Pass `tools=[]` for none, or name the tools
  it should have, such as `tools=["Read"]`; either silences the warning. Nothing else about the
  run changes.

### Changed

- The Claude Agent SDK example in `decimalai.claude_agent_sdk`'s docstring and in `agent_config()`'s
  names the model, the tools and the settings: `ClaudeAgentOptions(model="claude-haiku-5-5", tools=[],
  setting_sources=[])`, and prints only the final answer. The old example passed only `max_turns`,
  so a run took the machine's own Claude Code setup: its default model, its shell and file tools,
  and its plugins and hooks. Only the examples changed.
- `decimalai skills add` tells you how to try the skill in the framework your project uses. It
  always said `pip install "decimalai[openai-agents]"` and set `OPENAI_API_KEY`, so a Claude
  Agent SDK or CrewAI project got the wrong install line and the wrong key. It now reads the
  project's `pyproject.toml`, `requirements*.txt` and the imports in its Python files (the top
  folder and one below, never a virtualenv), and names that framework's install line, its
  model key and its docs page. A project that uses OpenAI Agents, or names no framework, still
  gets the runnable OpenAI Agents example; with no framework found it is labelled as an example
  and followed by the link to the other frameworks' pages. Nothing is imported or installed.

### Fixed

- Help and messages that said the wrong thing. `decimalai init --framework adk` or
  `--framework pydantic-ai` on Python 3.10 said pip "installs an older decimalai release"; since
  0.28.4 it installs this one without the framework, and `agent_config()` then raises an
  ImportError that names Python 3.11, which the note now says. `decimalai compat-check --help` said
  the command always exits 0; it exits 1 when the check can't run (no API key, an agent it can't
  find, an API it can't reach). `decimalai skills benchmark --help` gave models that no longer
  exist as examples (now `gemini-3.6-flash`, `claude-haiku-5-5`) and explained `--runs` with
  internal terms.

## [0.29.2] — 2026-11-19

### Changed

- `decimalai agents apply-pack` names the numbered version it writes the way the dashboard now
  does: "Writes Config v4 on the agent's Versions page." and "✓ Applied the Support pack to
  order-support (Config v4)", where it said "setup v4". The version is the agent's prompt and
  skill list, what `agent_config()` returns; the dashboard and docs call it the Config version
  from now on, and it is unrelated to the Code version DecimalAI detects from your code. Only
  the wording changed: the number, the command, its flags and the API are the same.

## [0.29.1] — 2026-11-18

### Fixed

- A run in which a framework's own skill loader listed skills and the model opened none shows
  **Loaded: None** in the trace's Recorded skills, not **Not reported**. Every trace sends
  `skills_loaded_by_agent: []` whether or not its loads could be seen, so the platform keeps an
  empty list only when the run says they were watched. The trace now carries
  `skills_loads_watched`, set when DecimalAI watched the framework's loader (Claude Agent SDK,
  ADK, Strands, CrewAI and the other native loaders). A run with a Router decision (`routing_id`)
  already shows None with any SDK version: the platform reads the id as the same sign.
- A trace says which tool each model turn called, and with what, for the OpenAI SDK and anything
  else OpenInference traces (CrewAI, LlamaIndex, the Anthropic SDK through OpenInference). A turn
  that only called a tool was recorded as an empty assistant message, so the dashboard's **LLM
  Call** showed what `lookup_order` returned but not that it was called, or with `ORD-1001`. Each
  message in `rendered_input` that made calls now carries them as `tool_calls`
  (`{"id", "type": "function", "function": {"name", "arguments"}}`), and so does a reply's
  `output`, with every call of a Responses API reply that called several tools at once. The
  message's text is unchanged (empty for a turn that only called tools).
- LlamaIndex on Claude records each call's input and output tokens. Every trace of a LlamaIndex
  run on a Claude model showed 0 tokens and no cost: llama-index-llms-anthropic hands over the
  response as a dict whose `usage` is still an `anthropic.types.Usage` object, and the handler
  read it as a dict, raised, and kept nothing. When the Claude call was the whole run (a bare
  `llm.chat()` or `llm.complete()`, no query engine), the trace was never sent at all, and its
  spans stayed in memory. Usage is now read as a dict or an object at every level, from a query
  engine's answer, streamed or not, and from a bare call. A response in a shape the handler does
  not know costs its counts, never the trace.
- A bare streamed LlamaIndex call records its input and output tokens, with any provider:
  `llm.stream_chat()`, `stream_complete()`, `astream_chat()` and the like, with no query engine
  around them. The trace was sent the moment the stream was handed back, before any token had
  arrived, so it never had counts. It is now held until LlamaIndex reports the call finished,
  which it does once the stream has been read to the end. The stream itself is not touched: it
  yields exactly what the LLM produced. A stream the caller stops reading, or drops, still sends
  its trace (without counts) when Python collects it, and one that fails partway sends it marked
  as an error. An LLM built on LlamaIndex's `CustomLLM` that streams through its default
  `astream_chat` sent each such call as two traces; it now sends one.
- LlamaIndex traces record Claude's prompt-cache counts. A cached Claude prompt is billed in three
  parts: the uncached input, the tokens read from the cache, and the tokens written to it. Only
  the first was recorded, so a cached run was priced as if the rest had not been sent.
  `cache_read_tokens` and `cache_creation_tokens` now carry Anthropic's `cache_read_input_tokens`
  and `cache_creation_input_tokens`, for a streamed call too when Anthropic reports them on the
  stream's last event. An OpenAI call records `prompt_tokens_details.cached_tokens` as
  `cache_read_tokens`, which, as OpenAI counts it, is a part of the input rather than an addition
  to it. A Claude model reached through an OpenAI-compatible proxy reports that shape too; its
  cache read is taken out of the input, so it is not billed twice. A cache count the provider did
  not report stays empty, not 0.
- An agent traced through the OpenTelemetry exporter (`decimalai.otel`) no longer loses a run's
  trace when registering its manifest fails, for example on a timeout or a refused (429) request.
  The trace was sent straight away under an id DecimalAI had never stored, and was rejected with
  "manifest_id ... does not exist". It is now held, as the other integrations already do: the
  registration is retried in the background for 31–62 seconds, and the trace is sent under the id
  DecimalAI stored. If the registration never succeeds, the trace is not sent, and
  `decimalai.export_status()` says why. A 401 or 403 is not retried.

## [0.29.0] — 2026-11-16

### Added

- `decimalai.evaluate()` and `evaluate_async()` run a Claude Agent SDK agent: pass
  `decimalai.claude_agent_sdk.agent_config()` and your own function that answers one question,
  `evaluate(support, "cases.jsonl", evals=CHECKS, run=reply)`. Each case calls `reply()` once; the
  `support.run()` it opens asks for the case's setup (`prompt_version=`, `exclude_skills=`), and its
  trace comes back to `evaluate()`, which checks it, attaches the results and sends it once as an
  evaluation run. A case whose function made no run of the agent, or two, and a run that ended in an
  error (such as `error_max_turns`), are reported as that case's error. The framework registry's
  `evaluate()` cell for the Claude Agent SDK is now "✅ (`run=`)".

### Changed

- A check reads a Claude Code MCP tool by its own name: `mcp__support__flag_for_billing` is
  `ToolCallView(name="flag_for_billing", mcp_server="support")`, so one check reads every framework's
  runs alike. This applies to production checks on Claude Agent SDK traces too: a check comparing
  against the full `mcp__…` name no longer matches. A tool result made of text content blocks (an
  MCP tool's, or an Anthropic `tool_result`'s) is read as its text, so
  `str(call.result).startswith("Flagged")` works.
- A Claude Agent SDK trace carries the whole final answer (`final_output`, up to 20,000 characters),
  not only its first 500, and a run that ended in an error says which one in `error_message`.

### Fixed

- The `decimalai.evals.llm_evaluators` docstring's custom-model example named
  `claude-3-5-haiku-20241022`, which Anthropic retired on 2026-02-19, so copying it failed. It now
  names `claude-haiku-5-5`.

## [0.28.4] — 2026-11-14

### Fixed

- On Python 3.10, `pip install "decimalai[adk]"` and `pip install "decimalai[pydantic-ai]"`
  installed decimalai 0.13.9 with no warning. google-adk 2.12 and pydantic-ai-slim 2.56 need
  Python 3.11, so pip went back through older releases to the last one whose framework floor
  3.10 could meet, which has no `skills add` and no `adk.agent_config()`. Both extras now apply
  only on Python 3.11 or newer: on 3.10 you get this release, and `agent_config()` says the
  framework needs Python 3.11.

### Changed

- The framework registry has an `evaluate()` column: ✅ for the OpenAI Agents SDK, the one
  framework whose agent `decimalai.evaluate()` can run, and "—" elsewhere. It is in the JSON
  too, as a new field. The README's Supported Frameworks section now lists the frameworks and
  links to the docs' capability table, generated from this registry, instead of keeping its
  own copy, which had drifted.

## [0.28.3] — 2026-11-11

### Fixed

- `decimalai skills search` no longer prints test counts that never happened. It multiplied a
  skill's with-skill pass rate by a case count that was sometimes counted differently, so
  open-gsd-gsd-workspace read "Passed 8 of 16 ... and 3 of 16 without it" for a run that passed 12
  of 23 and 5 of 23. When a count would not come out whole, it now prints the two rates instead.
  (The registry now sends the matching count as well.)
- `decimalai skills add` links a namespaced skill's page by its id. "Steps for other frameworks"
  linked `https://app.decimal.ai/skills/<owner>/<name>`, a 404: the page's address is one path
  segment. A plain name links by name as before.
- README: the Claude Agent SDK adapter's `agent_config(name)` and its `load_skill` tool are
  documented; two rows still called it tracing-only. Two out-of-date FAQ and examples lines
  corrected.

## [0.28.2] — 2026-11-10

### Fixed

- `decimalai.evaluate()` waits out a rate limit. On a Free key, four cases at once exceeded the
  request limit: cases errored, and a run that couldn't load a skill was scored as though the model
  had chosen not to. Evaluation runs now wait, and a case that still can't get a skill it asked for
  is reported as an error, not a failed check.
- `@decimalai.trace` works on `async def`. It used to end the trace as soon as the coroutine was
  created, so an empty trace went out and `log_llm_call` inside the coroutine raised "No active
  trace". A generator still ends the trace when it is created: use `start_trace` inside it.
- `@decimalai.trace(session_metadata=..., turn_index=...)` reach the trace. They were accepted and
  dropped.
- `decimalai datasets build --verdict` filters. It sent a field the API does not read.
- `decimalai datasets list --agent-name` filters. It was accepted and not sent.
- `decimalai evaluators add --template` keeps the template's category. `--category` defaulted to
  `quality` and overrode it.
- List commands print whole ids (`traces list`, `manifests list`, `evaluators list`, `datasets
  list`, `datasets show`), since `traces show` and the others need the whole id.
- `decimalai regression-check --format github` no longer labels an `unverified` result "No
  regression". The annotation's level follows the size of the change, as the exit code does.
- `decimalai regression-check`'s report states the `--trace-window-days` it used, not always 30.
- `decimalai repair apply` prints no link to a page that does not exist.
- `decimalai skills push` no longer says publishing runs a free verification. It has not since
  August; `decimalai skills benchmark` is the way to a verified result.
- `decimalai skills pull` no longer prints "(provisional)", which the registry's own pages do not
  say.
- `decimalai evaluators add --help` names a template that exists (`helpfulness`).
- The warning for `tool_use_behavior="stop_on_first_tool"` recommends a call that works,
  `StopAtTools(stop_at_tool_names=[...])`. `StopAtTools([...])` raises `ValueError`.

## [0.28.1] — 2026-11-04

### Fixed: `skills search` no longer prints counts it knows are wrong

Before August 2026 a benchmark stored a case as failed when no check separated the with-skill and
without-skill runs, even when every check passed, and those counts were never repaired.
`browser-automation` stored 2 of 23 where its own checks say 23 of 23. A skill's page corrects this,
but `skills search` printed the stored count with no note. It now says the skill was tested under
older counting and shows no count. `--json` still prints the registry's answer.

## [0.28.0] — 2026-11-03

### New: `decimalai skills search <query>`, with no key

The terminal could not find a skill without the MCP server or the plugin. `decimalai skills search`
reads the public registry anonymously. Each result says how an agent did with the skill and without
it, the same sentence the skill's page leads with, and gives the command that adds it. A blocked
skill is named apart with no such command. `--json` prints the registry's answer. Exit 8 means the
registry could not be reached or did not answer.

### Changed: the CLI starts from skills

- `decimalai --help` says what the product is, says `Start with: decimalai skills add <name>`, and
  lists `skills` first.
- `decimalai skills add` ends with how to try the skill: a question that names the skill and, when
  DecimalAI wrote one, comes from a test a model failed without it and passed with it, and where to
  ask it. The Claude Code line now carries the project's absolute path, so it also works outside a
  git repository.
- A skill's `allowed-tools` notes print as one line in `add`, `install`, `update` and `pull`.
  `--json` keeps one note per tool.
- `decimalai init` with no key says that skills need no key or account and points at the
  Quickstart, and still exits 1, since it checks a key. Its success output no longer advertises the
  demo commands or the old notebook. `Settings → API Key` is now `Settings → API keys`.
- The package description, README and `AGENTS.md` use the one sentence, and the README leads with
  `skills add` and `agent_config()`.

## [0.27.2] — 2026-11-02

### Fixed: a skill too large to inject no longer costs the turn its skill

On an adapter that injects skill text (CrewAI, or `load_skill_tool=False`), the top-ranked skill was the
only one tried. If it was over the per-body limit, nothing was injected even when the next row would have
fit, and the model had no way to load one. The router now tries up to two more rows, and only after a
refusal, so a turn whose top row fits makes no extra request.

### Fixed: the generated Support check works beyond GPT-5.4

- **`check_agent.py` no longer fails on any model outside GPT-5.4 because its judge ran out of room.**
  The judge's verdict was capped at 1,024 tokens. A verdict needs up to about 2,200 tokens, and a Gemini
  model's thinking counts against the same cap, so the verdict was cut off and the reply was never
  graded. The judge now gets 8,192 tokens with low reasoning effort, and asks once more if it gets no
  verdict. Other `decimalai.evals` evaluators are unchanged.
- **A judge failure is now visible.** The check printed `behavior=FAIL` with no reason. It now says the
  reply was not graded and why, and reports `provider` to the platform.
- **The generated Support agent no longer invents a policy.** Its prompt told the agent to "state the
  applicable policy path", including on tickets that supply no policy, and the check then correctly
  failed the reply for inventing one. It now describes a process only when the ticket supplies one.
  A project generated earlier keeps the old sentence until you regenerate it.
- **The generated agent's draft guard no longer rejects sympathy.** "I can see why that looks like a
  double charge" was treated as a promise to act, and a model that kept writing it used up its revisions
  and returned no reply. Promises such as "I can see to it" are still refused.

## [0.27.1] — 2026-10-31

### Fixed: Anthropic token estimates are not recorded as model generations

- CrewAI's current Anthropic integration estimates prompt sizes through
  `messages.count_tokens()`. OpenInference records those requests with a model name,
  so DecimalAI also recorded them as LLM calls alongside the actual generations.
  Token-count requests now remain visible as spans without becoming `llm_calls`.
  Real generations still count when their usage is missing or zero.

## [0.27.0] — 2026-10-31

### New: a route tells the platform how long it will wait

- Every `POST /skills/route` now sends its read budget as `X-Decimal-Route-Budget` (seconds; 5 by
  default, `DECIMALAI_SKILL_ROUTE_TIMEOUT_S` to change it). The platform sizes how long the
  query's embedding may wait to it, so raising the budget gives a slow embedder more time instead
  of the route degrading to keyword ranking after 4 s. Without the header the platform keeps
  today's 4 s wait, so older SDKs and the default budget behave exactly as before.

### New: `agent_config()` for the Claude Agent SDK

- `from decimalai.claude_agent_sdk import agent_config`, then
  `async with support.run(question) as run:` and
  `async for message in run.query(options=ClaudeAgentOptions(...))`. Each run gets the agent's
  saved prompt with its skill menu as the system prompt, and `load_skill` as an in-process MCP tool
  (`mcp__decimalai__load_skill`), and records one trace. Your other options are kept as you pass
  them (your MCP servers and allowed tools, the model, limits), and the options object is not
  changed. The Claude Agent SDK had tracing and Claude Code's own disk loader
  (`skills_plugin()`) before, but no routed skills.
- `support.conversation().run(message)` keeps one chat's first prompt and tool schema and resumes
  its own Claude session. `resume`, `session_id` and `continue_conversation` in your options are
  refused, because they would restore a session under a different prompt; so is native `skills=`,
  which would load the skills a second way.
- With no API key and no `init()`, it runs keyless like every other binding: the `fallback=` prompt,
  the skills `.decimal/skills.toml` lists read from disk, and nothing sent.
- `decimalai init` has no Claude Agent SDK template yet; it says so.

### Fixed: on anthropic 2, every Tool Runner call is traced with its prompt and history

- anthropic 2.x's Tool Runner (and `client.beta.messages.thread()`) sends each request after the
  first on a message thread the API keeps (`message-threads-2026-08-12`): the request names the
  reply it follows and carries only what is new, a tool result, with no `system` and no `tools`.
  The model is given the whole conversation, but the trace recorded the request as sent, so every
  call after a run's first had no system prompt and no history. `decimalai[anthropic]` allows
  anthropic 2.3.0, so a fresh install got this with `decimalai.anthropic.agent_config()` and
  `init(anthropic=True)`.
- Each later call is now recorded with the thread so far: the earlier turns, their replies, then
  what it sent. That is the same `rendered_input` as `tool_runner(thread=False)`, which sends
  the whole history every time, and it holds across runs when a chat keeps one thread. The
  call's span says so (`decimalai.message_thread`: `previous_message_id`, `earlier_turns`).
  A call whose earlier turns this process never saw is recorded as sent, and its span says
  `earlier_turns: not_seen`: Anthropic has no way to read a thread back. anthropic 1.x sends no
  threads and is unchanged.

### Fixed: on Pydantic AI 2.63, a Claude call's trace keeps the agent's prompt

- Pydantic AI 2.63 adds a fixed system message to every request to a model with no
  mid-conversation system role, Claude among them, saying what its `<system>` tag means. Its
  traces carry the agent's instructions apart from the messages (`gen_ai.system_instructions`),
  and DecimalAI added them to a call's `rendered_input` only when the messages held no system
  message. So on 2.63 every Claude call's trace showed that sentence and not the agent's prompt,
  with `decimalai.pydantic_ai.agent_config()` and with any traced Pydantic AI agent. The model
  was given the prompt all along: only the trace lost it.
- The instructions now lead a call's `rendered_input` whatever the messages hold, and are recorded
  once when the messages already carry the same text. The same goes for an agent with both
  `system_prompt=` and `instructions=` on any Pydantic AI version, whose instructions the trace
  dropped before. For a Pydantic AI agent traced without `agent_config()`, the instructions are
  again the prompt its manifest records, not the 2.63 sentence.

### Fixed: on Pydantic AI 2.63, a skill the harness loads is reported again

- From Pydantic AI 2.63 (pydantic-ai-harness 0.63), `load_capability` returns only a line
  saying the skill loaded, and the skill's text reaches the model on the next request as an
  instruction change. `decimalai.pydantic_ai_harness.skills()` read the text from the load's
  result, so on 2.63 no load was reported: traces carried no activation of the skill the model
  read. The model was given the skill all along.
- The observer now also reads the loaded text from the run's history, the text the model was
  sent, and reports each load once per run, with the version those bytes belong to. A
  conversation's earlier runs are not counted again. Pydantic AI before 2.63 is unchanged.

### Fixed: timeouts and cancellation retain an error cause

- Manual traces record cancellation as an error. Manual tracing and Google ADK retain the
  exception type when its message is empty, so a bare `TimeoutError` or `CancelledError` no longer
  produces a failed trace with no cause. The original exception still reaches the caller.

### Fixed: a Google ADK model call's output tokens include its thinking

- `DecimalAIPlugin` recorded a model call's output as ADK's `candidates_token_count`, the answer
  alone. ADK reports the thinking apart, as `thoughts_token_count` (its `AnthropicLlm` takes it out
  of Anthropic's `output_tokens`), and it is billed as output. So on a model that thinks (Claude
  Sonnet 5.5 and Opus 5.5 always do, as do Gemini's thinking models) the trace held less output than
  was billed, and the cost DecimalAI estimates from it was low. A call's output tokens are now the
  answer plus the thinking: what Anthropic or Gemini billed. On a Claude call with 107 thinking
  tokens that was 115, where 0.25.1 recorded 8.
- Through ADK's `LiteLlm`, `candidates_token_count` already holds the reasoning, and it is not
  counted twice.

### Fixed: a Claude call's input tokens are the uncached remainder, with the prompt cache apart

- Anthropic bills a cached prompt in three parts at three prices: `input_tokens` (the uncached
  remainder), the cache read and the cache write. A trace keeps that split for a Claude call
  (`input_tokens`, `cache_read_tokens`, `cache_creation_tokens`). The Claude Agent SDK binding
  already did. LangChain (`decimalai.langchain`), Google ADK (`DecimalAIPlugin`) and the
  OpenTelemetry path (Pydantic AI's `agent_config()`, and the OpenInference spans of
  `decimalai.anthropic` and `init(anthropic=True)`) recorded the framework's input count instead,
  which includes the cache. On a cache hit the trace therefore billed every cached token as fresh
  input. For example, LangChain recorded 2,861 input tokens where Anthropic billed 17 plus a
  2,844-token cache write, and the write was not on the trace. These now record the remainder as
  `input_tokens` and the read and write apart.
- Pydantic AI writes the cache counts as `gen_ai.usage.cache_read.input_tokens` and
  `gen_ai.usage.cache_creation.input_tokens`, which are now read. Before, its Claude calls carried
  no cache counts at all.
- OpenAI and Gemini calls are unchanged: their cached tokens are part of the input count, which
  stays whole.

## [0.26.0] — 2026-10-26

### New: `decimalai.evaluate()`, cases run through your agent and checked, setup against setup

- `decimalai.evaluate(agent, "cases.jsonl", evals=[...])` runs each case once through an OpenAI
  Agents SDK `Agent` built from `agent_config()`, runs your `@eval` checks on each run's trace, and
  returns an `EvalReport`: `print()` it for each check's counts and the failures with their trace
  links. `report.compare(other)` puts two setups side by side, with the cases whose outcome changed.
  It counts; it does not call a difference an effect (a few cases, run once each, vary between runs
  of one setup too). `await decimalai.evaluate_async(...)` is the same on a running event loop.
- `prompt_version=4` runs every case on that saved prompt version instead of the served one, and
  `exclude_skills=["refund-policy"]` leaves skills out (not listed, and `load_skill` refuses them).
  Neither changes what production serves.
- A case is a JSON object with an `input`; `id` names it, `context` goes to `Runner.run(context=...)`
  (or pass `context=lambda case: ...` for a typed one), and every other field is yours: checks read
  the row as `trace.case`. A check that raises is reported as an error on its case, never as a skip.
- Each case is an evaluation run: its trace goes out once, with the checks' results attached, as
  `source_type="evaluation"`, and DecimalAI keeps it out of the agent's own numbers (Home, Versions,
  experiments).
- `TraceData` gains `case`, `skills_offered` and `skills_loaded` (the skills listed to the model and
  the ones it loaded with `load_skill`).

### New: per-run overrides, `support.override(...)` and `run(prompt_version=, exclude_skills=)`

- On OpenAI Agents, `with support.override(prompt_version=4) as trial:` around `Runner.run` makes the
  runs inside use that version (or leave skills out, `exclude_skills=`); `trial.trace_id` and
  `trial.trace_url` name the run's trace. On `decimalai.agent_config()`,
  `support.run(message, prompt_version=4, exclude_skills=[...])`, with `run.trace_id` inside an
  OpenTelemetry run. Both are evaluation runs, as above.
- Fail closed: a run DecimalAI cannot confirm the override for does not start on the served setup.
  It raises `decimalai.EvaluationNotApplied` for an unknown version or skill name (saying what the
  agent has), no API key, an outage, or a DecimalAI backend from before evaluation runs.
- Needs a DecimalAI backend that serves evaluation runs (`evaluation` on `GET /skills/menu` and
  `POST /skills/route`).

### New: `decimalai agents apply-pack`, a role pack on an agent that already exists

- A pack applied only when an agent was created (`agents create --pack`); an agent that already
  existed could not take one. `decimalai agents apply-pack AGENT PACK` makes the pack's starter
  prompt the agent's next prompt version (the earlier ones stay on the Prompt tab) and adds its
  starter skills; skills already on the agent stay. It is one change on the agent's Versions
  page, the same Review & apply the dashboard runs.
- It shows what changes first and asks (`--yes` skips the question, `--dry-run` changes nothing),
  then lists the starter's `<blanks>` to fill in on the Prompt tab. Your code doesn't change:
  `agent_config()` reads the new prompt and skills on its next run.
- `--keep-prompt` adds only the skills, `--no-starters` takes only the prompt, `--skill` adds more.
  A skill DecimalAI refuses (blocked, or past your plan's skill limit) is left out and named, and
  the rest applies. An agent pinned to an older prompt version keeps its pin, and the command
  says the new text is saved but not served.
- New client methods behind it: `DecimalAIClient.preview_agent_setup()` and `apply_agent_setup()`.
  Needs a DecimalAI backend with Review & apply's `set_prompt_text` change (decimal.ai has had it
  since 2026-10-23).

### Fixed: `decimalai traces import --format` refuses a format it doesn't know

- `--format` takes `auto`, `json` or `jsonl`. Anything else (`--format josn`) now stops with a
  usage error before any request is sent; before, an unknown value was imported as JSON. Thanks to
  @Doomguy-BFG9000 ([#24](https://github.com/decimal-labs/decimalai-python/pull/24)).

## [0.25.1] — 2026-10-23

### Changed: a skill the SDK creates reaches only the agents you add it to

- `SkillRouter.create_skill()`, `sync_skills()` and `fork()` default to `offer_scope="restricted"` and
  always send it, so a new skill goes on the agent you name (`agent_name=`) and no other, whatever the
  platform's own default for a request that says nothing (every agent, for an API key, until its
  contract step). Pass `offer_scope="workspace"` for every agent. Skills that already exist keep
  theirs. Through 0.25.0 these sent nothing unless asked. `skills benchmark`'s sync sends it too.
- `decimalai skills sync` takes `--to-agent NAME`, as `skills add` does (every synced skill goes on
  that agent, made if it doesn't exist yet, except one someone removed from it on the dashboard),
  and `--offer-scope restricted|workspace`. It names what went on the agent and what was left off, says
  when the agent could not be made, and says when the skills it created are on no agent.
  `--dry-run` says which agents new skills would reach.
- `sync_to_platform()` takes `agent_name=` and `offer_scope=` the same way.
- The LangChain and OpenAI Agents boot sync (`instrument(disk_sync=True)`) with no agent named still
  uploads the skills you wrote, and logs one warning when it created any: they are on no agent until
  the agent is named (the next boot adds them) or they are added on the dashboard.

### Fixed: a block-scalar description is its text, not `>-`

- A `description: >-` (or `|`, `>`, with `+`/`-` chomping and an indentation digit) read by the
  SDK's simple frontmatter reader, used when `skillevaluation` is not installed and for frontmatter
  the full YAML reader refuses, kept the marker as the value and dropped the text below it, so a
  sync posted `>-` as the skill's description. It now reads as the platform reads it: `|` keeps line
  breaks, `>` folds them, and the keys after it still read.

## [0.25.0] — 2026-10-23

### Changed: an agent's skills live in one place: the project's list before a key, DecimalAI after

- Without a DecimalAI key, an agent uses only the skills its project lists in
  `.decimal/skills.toml`: registry skills under `[skills]` that the lock installed, and skills you
  wrote, under the new `[authored]` table (`decimalai skills add <folder>` lists a folder in
  `.agents/skills`). A folder there that the file does not list (a Codex or Cursor skill, say) is
  left out, and named once. The registry is never searched with a run's message: 0.24's
  per-message search, its relevance cutoff and adding a registry skill when the model loaded it
  are gone, so a keyless run sends nothing at all.
- The first keyed run of an agent copies the list onto it once: registry skills are assigned at
  the lock's versions, and skills you wrote are uploaded and added. `.decimal/link.toml` records
  what was copied (a project 0.24 connected reads as having copied everything its file listed). A
  skill the copy could not give the agent is named, with how to add it; the copy is not retried.
  After that the agent's skills live on DecimalAI, and a run never changes them: a later start
  reads local files only, and says once when `skills.toml` lists a skill the agent was not given
  (or at another version), or when a skill you wrote no longer matches DecimalAI's copy.
- `decimalai skills add` in a connected project (or with the new `--to-agent NAME`) puts the skill
  on the agent on DecimalAI instead of the file: a registry skill is assigned (pinned with `@N`,
  else following the latest), a skill you wrote is uploaded and added, and `link.toml` records it.
  When DecimalAI keeps an uploaded skill off the agent (a skill of that name may be deleted
  there), the CLI and the first keyed run say so instead of reporting it added.
  `decimalai skills remove <folder>` takes a skill you wrote off the list (its folder stays); in a
  connected project it says the agent keeps the skill on DecimalAI.
- `decimalai skills sync` lets DecimalAI's copy win when a skill was edited both there and
  locally, and first copies your file to `.decimal/backup/sync-<time>/<name>/SKILL.md`; with no
  directory it also syncs the listed skills you wrote, and records the synced text so runs stop
  naming it. A platform without that rule answers 422, and the sync (and the first keyed run's
  upload) asks again with the newer edit winning.

### New: `decimalai.openai.agent_config()`, for your own OpenAI SDK loop

- For code that calls OpenAI's Chat Completions or Responses API itself, the most common way an
  agent is built. `support = agent_config("support")`, then one run per user message:
  `with support.run(question, variables=customer) as run:` gives `run.system` (the saved prompt,
  filled, then the skill list), `run.message` (the user turn), `run.tools` (`load_skill` as a Chat
  Completions tool) and `run.response_tools` (the same tool for the Responses API, strict). Answer
  each tool call with `run.tool_result(call) or your_own(call)`: it returns the `tool` message (Chat
  Completions) or the `function_call_output` item (Responses API) for a `load_skill` call, and
  `None` for any other tool. `run.load_skill(name)` gives the text alone.
- Each run is one trace, filed under the agent, with no other setup: `agent_config()` turns OpenAI
  tracing on for the calls made inside its runs (only those), as the Anthropic module does. Until
  now, raw OpenAI code used `decimalai.agent_config()`, translated `run.tool_spec` itself, and
  needed `init(openai=True)`, `agent_run()` and an extra package for its runs to reach a trace.
- `async with` and `await run.atool_result(call)` for `AsyncOpenAI`; `support.conversation()` keeps
  a chat's system text and tool the same for every message, and `chat.state` resumes it. The tools
  are plain dicts and calls are read as SDK objects or dicts, so OpenAI-compatible endpoints and
  LiteLLM's `completion()` take the same run (their calls carry the run's record, untraced unless
  made through an `openai` client).
- The config is an `OpenAISDKAgentConfig`, so `print(support)` tells it apart from the OpenAI
  Agents module's `OpenAIAgentConfig`.
- `decimalai init --framework openai` writes the agent as a Chat Completions tool loop with an
  example tool, keyless like the other templates.
- The `[openai]` extra now installs `openinference-instrumentation-openai` beside `openai`, so
  `init(openai=True)` and the module's tracing need no second install line.

### New: `decimalai.google_genai.agent_config()`, for your own Gemini calls (`google-genai`)

- The same run for the Gemini API's SDK: `with support.run(question, variables=customer) as run:`
  gives `run.system` (for `system_instruction`), `run.message` (the user turn, as text) and
  `load_skill` twice: `run.tools` as a Python function, which the SDK's automatic function
  calling runs (in a chat, as google-genai recommends), and `run.tool_params` as a function
  declaration for a loop of your own, whose calls `run.tool_result(call)` answers with a
  `function_response` part (`None` for your own functions). `async with` gives an async
  function for `client.aio`; `support.conversation()` keeps a chat's instruction and tool.
- Each run is one trace, filed under the agent, with no other setup (`agent_config()` turns
  OpenInference's google-genai instrumentor on for its runs only).
- `decimalai init --framework google-genai` writes a hand-written `generate_content` loop:
  automatic function calling raises `KeyError` when the model asks for a function you did not
  pass (a saved prompt can name one), and the file must answer such a call, not crash.
- The new `[google-genai]` extra installs `google-genai` and the instrumentor. The conformance
  matrix grades it (and `init(google=True)`, which had no driver) against a stub of
  `generateContent`.
- Checked live on `gemini-3.5-flash` (2026-10-23, keyless), with a skill holding a token made
  for the run, which is the only way to answer the question: a control without `agent_config()`
  does not answer it, and a chat whose automatic function calling runs `run.tools` and a
  hand-written `generate_content` loop over `run.tool_params` and `run.tool_result` both do. The
  traced, keyed path is graded against the stub.

### Changed (breaking): LangChain agents get their prompt and skills from `agent_config()`, a `create_agent` middleware

- `decimalai.langchain.agent_config("support")` returns the agent's prompt and skills as one
  middleware: `create_agent(model, tools=[...], middleware=[support.middleware])`. Every model
  call gets a system message (the saved prompt, filled from the run's `context=`, then the
  agent's skill list) and a `load_skill` tool; the model reads a skill's full text with it, as a
  tool result. Its runs are traced (it turns LangChain tracing on, like the other bindings) and
  filed under the agent, with their prompt record.
- A thread (a `thread_id`, with a checkpointer) keeps its first message's system message and
  `load_skill` definition, in its private state, for every later message. Claude rejects a
  changed system prompt once a thinking block is in the history, and an unchanged prefix is what
  a prompt cache reuses; a prompt saved mid-chat reaches the next thread. A later message whose
  skill list is cut to fit is routed on its own text, and the skills it picks that the thread has
  not shown arrive as one tagged human message after the user's.
- A hand-built LangGraph graph uses `support.system_message(messages, context=...)` (or
  `asystem_message`) and `support.tools`.
- It warns when `create_agent(system_prompt=)` is also set (pass your code's prompt as
  `agent_config(..., fallback=...)`), when another tool is named `load_skill`, when Deep Agents'
  skills run beside it, and on an async run on Python 3.10 (its trace leaves the model calls out).
- **Removed:** the skill loader that patched `BaseChatModel.invoke`/`ainvoke`/`stream`/`astream`,
  and `instrument()`'s `enable_skill_loader`, `enable_load_skill_tool`, `skill_body_top_k`,
  `priority_skills` and `runtime_policy` (passing one raises `TypeError`).
  `decimalai.init(langchain=True)` and `instrument()`
  trace only; the first traced run with no `agent_config()` middleware says so, once
  (`init(langchain=True, skills=False)` silences it). `instrument()` reads and uploads local
  `SKILL.md` files only when asked (`disk_sync=True`, `skill_dirs=`, or the harness authority), as
  the OpenAI Agents adapter does.
- The `[langchain]` extra now installs `langchain` (create_agent and its middleware) beside
  `langchain-core`, which brings `langgraph` with it.
- `decimalai init`'s LangChain template is the middleware, with an example tool and no
  `init()`; it runs keyless like the other templates.

### Changed: Pydantic AI's `agent_config()` traces its runs with no other line

- `Agent(capabilities=[agent_config("support")])` is now the whole setup, as on the other
  bindings: no `decimalai.init(otel=True)`, no `Agent.instrument_all()`. `agent_config()` puts
  DecimalAI's OpenTelemetry exporter on the global tracer provider (an app with its own sets it up
  first), sending only DecimalAI runs, and each run of the capability is instrumented with Pydantic
  AI's own `Instrumentation`, for that run alone: its model calls and its tool calls, results
  included, for any provider. Other agents in the process are not instrumented.
- A run (`run_stream()` included) is a trace of its own, rooted in DecimalAI's run span and linked
  to the span open when it started (a web request's, say), as an Anthropic or OpenAI run is. A
  conversation's runs carry its
  `conversation_id` as the trace's session. A later run whose routing decision is still in flight
  when it ends keeps its trace open until the decision lands (a few seconds at most, off the run's
  path; `decimalai.flush()` waits for it), so the trace carries it, as on the other bindings.
- Existing setups keep working, without double reporting: a run the app already instruments
  (`Agent.instrument_all()`, `Agent(instrument=...)`, an `Instrumentation` capability, Logfire)
  keeps that instrumentation, inside DecimalAI's run span, and a run whose model's SDK
  `init(openai=True)` (or `anthropic=True`, `google=True`) traces is not instrumented again.
- `support` is now two capabilities in one, which Pydantic AI places apart: the prompt, skill list
  and `load_skill` where you list `support`, so instructions keep your order, and the run span
  outermost, around Pydantic AI's `Instrumentation`. `support.get_toolset()` is still
  `load_skill`'s toolset.
- `decimalai init --framework pydantic-ai` writes no `init()` and no `Agent.instrument_all()`, like
  the other `agent_config()` templates. So the documented file starts with DecimalAI unreachable:
  `init(otel=True)` verified the key at startup and raised `DecimalConfigError` before
  `agent_config(fallback=...)` could run its fallback.
- `agent_config(..., on_trace=...)` gets each run's finished trace before it is sent, and a run
  inside `decimalai.start_trace()` is filed as that trace's child (`parent_trace_id`), so a load the
  router also logs on the enclosing trace is credited once — as `decimalai.anthropic` and
  `decimalai.openai` runs do. The conformance matrix now grades Pydantic AI's C15 and C16.

### Changed: an OpenAI Agents chat on Claude keeps its instructions and `load_skill`

- Runs that share a `RunConfig(group_id=...)`, the Agents SDK's chat thread id, on a Claude model
  (through LiteLLM) keep the first run's instructions and `load_skill` definition, byte for byte,
  as the Pydantic AI, Google ADK, Anthropic and LangChain bindings already do for a conversation.
  Claude rejects a turn whose instructions or tools changed since a thinking block in its history
  was made (HTTP 400, "The block is bound to a different conversation"), so a prompt saved in the
  dashboard mid-chat used to break the chat's next turn; it now reaches the next chat. Each message
  is still routed, for the record; a chat whose skill list was cut keeps its first decision.
- `support.conversation(group_id, state=saved)` and `chat.state` carry a chat to another process
  (store the state beside the chat's history), as `decimalai.anthropic`'s conversations do.
- A run's `load_skill` parameters are now its own: the names the run (or its chat) was shown, read
  when each model request is built, so a skill list that changes mid-run or mid-chat no longer
  changes a tool Claude already saw. Outside a run, `support.load_skill.params_json_schema` is the
  agent's whole list, as before.
- The workaround the docs gave (`ModelSettings.reasoning` unset, or Anthropic's `drop_block`) and
  its warning are gone. A Claude chat that sends thinking back with no `group_id` (or with tracing
  disabled, which hides it) gets one warning naming `RunConfig(group_id=...)`.
- Checked live on `claude-haiku-5-5` through LiteLLM 1.83 (the one LiteLLM that installs beside
  openai 3): a thinking chat across a prompt change, where turn 2 keeps its first instructions and
  gets 200, and the same history under freshly composed instructions gets 400. On Claude 5.x the
  chat passes `ModelSettings(reasoning=Reasoning(effort=...), extra_args={"thinking": {"type":
  "adaptive"}})`: the effort makes the Agents SDK send thinking back, and LiteLLM 1.83 would
  otherwise turn it into `budget_tokens`, which Claude 5.x refuses.

### Changed: a Google ADK run without `DecimalAIPlugin` says it is not traced

- `App(plugins=[DecimalAIPlugin()])` stays the one line ADK adds to `agent_config()`: the plugin is
  what makes an invocation a trace, and `agent_config()` does not install it. A run of an
  `agent_config()` agent by a runner without the plugin used to drop its record (prompt version,
  skills) without a word; it now logs one warning per agent that names the line to add. Nothing
  is said with tracing switched off (`init(enabled=False)`) or for a keyless agent, which sends
  nothing anyway.

### New: an agent's "always include" skills go into every run in full

- A skill set to "always include" on the agent (in the dashboard, or with
  `SkillRouter.set_always_include(agent, skill)` / `DecimalAIClient.set_always_include`) reaches
  every `agent_config()` run with its full text, for a skill nearly every answer needs, like a
  reply format. The platform lists such skills on its menu and route answers; the SDK fetches
  their text once per version. It ends the skill section of the system text (so a conversation
  keeps it with the list, inside the Anthropic module's cached block), and on LangChain goes in
  as one tagged message at a thread's first message. The run's trace says it was delivered, with
  its version, and `load_skill` answers for it that it is already loaded. An older platform lists
  none, and nothing changes.
- `decimalai init --project` (the Support project) sets its three Support skills to always
  include, and its agent is the LangChain middleware; it needs a platform that has the setting.

### New: agents can take part in experiments (skill holdouts and prompt splits)

- An `agent_config()` agent (`decimalai`, `openai_agents`, `pydantic_ai`, `adk`, `anthropic`,
  `langchain`) whose
  DecimalAI agent runs an experiment routes every run before its model call, and marks that call
  `experiments=this_run`. The platform then decides the run's arm in the same call (no extra
  request): a held-out skill is left out of that run's list, or a prompt split's B arm gets its
  prompt in the answer. Before, a run showed the previous run's decision and routed its own in the
  background, so an arm would have landed one run late. Background calls are marked
  `experiments=capable`, which is how an agent learns an experiment started. When answers stop
  naming one, runs go back to routing in the background.
- While an experiment runs, `load_skill` names no skills (the platform checks the name against the
  run's own decision), and a refused load tells the model the skill "isn't available for this run"
  rather than that it doesn't exist.
- A prompt split's B run uses the prompt its decision names, and its trace records that version
  (`decimal.prompt.version`). The agent's own prompt, which manifests declare, is unchanged, so a
  split doesn't re-register a manifest on every run.
- A conversation that starts during an experiment keeps its first decision for every message: one
  conversation is one unit of the experiment.
- Not taking part (they get the agent's configured setup): keyless runs, native skill loaders and
  `claude_agent_sdk`, `SkillRouter` used directly, and the CrewAI skill loader, whose runs can make
  several routing decisions.
- DecimalAI does not start experiments yet. Until it does, no agent runs one, and runs route as
  they did in 0.24.

### Changed: `decimalai init`'s files run without a DecimalAI key

- Every `agent_config()` template opened with `decimalai.init(agent_name=AGENT_NAME)`, and `init()`
  raises without a key, so the file `decimalai init` wrote died on that line for anyone who ran it
  without one (a teammate's clone, CI, a shell without `.env`), where `agent_config()` would have
  run keyless. The `--framework` templates call no `init()`: with a key, `agent_config()`
  initializes the SDK from the environment and turns its framework's tracing on (ADK's through
  `DecimalAIPlugin()`), under the name it is given.
- A non-default base URL, which `init(base_url=...)` carried, is set as `DECIMAL_BASE_URL` before
  the `decimalai` import, where keyed and keyless runs both read it; a value you export wins.
- The OpenAI Agents template gains an example `@function_tool` beside `*support.tools`.

### Changed: OpenAI Agents traces carry the whole final answer; an unreachable DecimalAI no longer holds up exit

- An OpenAI Agents run's trace carries its whole final answer (`final_output`, up to 20,000
  characters) beside the 200-character preview, and evals (`trace_to_trace_data`, so
  `batch_eval`) read it, so judges grade the answer rather than its first sentence and a half.
  Other adapters' traces carry the preview, as before.
- When DecimalAI cannot be reached, a failed manifest registration is one warning line naming the
  agent and saying its traces are held and retried in the background (the traceback is at DEBUG),
  in every adapter. Process exit no longer waits about 30 to 60 seconds per held trace: it waits
  while sends complete, gives up on one that makes no progress for about 5 seconds, and says how
  many traces were not sent.
- Messages that quote an agent's name read cleanly ("reading the prompt of 'bot'", where it
  printed `'bot''s prompt`).

### Changed: skills you create or sync can name their agent

- `SkillRouter.create_skill(agent_name=)` creates the skill opt-in (it reaches only the agents it
  is added to) and puts it on that agent in one call; on an older platform the SDK restricts and
  assigns it itself.
- `SkillRouter.sync_skills(agent_name=, add_to_agent="all" | "unless_removed", offer_scope=)` and
  `SkillRouter.fork(offer_scope=)`. The adapters' boot sync uses `"unless_removed"`: every synced skill goes
  on the agent except one a person removed on the dashboard, so a second agent booting from the
  same skills folder gets them too, and a removal survives a restart. The OpenAI Agents adapter's
  boot sync uses the name its traces carry (it used the `Agent`'s own `name=`, which made a second
  agent with the skills).

### Fixed: a run's prompt record no longer costs it its trace

- A run whose agent has no span of its own name gets its `agent_config()` prompt record on a
  `decimalai.prompt` span. That span had no start or end time, which the platform refuses, so the
  whole trace was rejected. It now spans the run, under the run's root span.

### Fixed: Pydantic AI traces show the skill text the model was given

- A `load_skill` result in a Pydantic AI run is recorded as a `tool` message carrying the skill's
  text. Pydantic AI 2.x sends a tool's result as a `tool_call_response` part with a `result` field
  (the GenAI semantic conventions call it `response`), inside a `user` message, and the exporter
  read only `response`: every Pydantic AI trace recorded an empty user message where the skill
  text was. The model always got the text; the trace could not show it, so nothing downstream
  that reads a model call's input (the platform's delivery signals among them) saw the delivery.
- The instructions Pydantic AI keeps in `gen_ai.system_instructions` (a JSON array of parts)
  become the call's system message, and the prompt a trace records is their text, not that JSON.
- Found by a new live test that runs every `agent_config()` binding against a real backend and a
  real model (`tests/integration/test_framework_live_binding_skill_loading.py`); the release gate
  runs it in its provider lanes, and ADK on an OpenAI model in its openai2 leg.

## [0.24.1] — 2026-10-21

### Changed: a keyless run's message travels in the request body

- A keyless `agent_config()` run searched the registry with `GET /api/v1/registry/skills?q=<message>`,
  which put each user message in a URL, where access logs and caches keep it. It now sends the
  message in the body of `POST /api/v1/registry/skills/search`, which answers the same results. A
  registry that does not have that route yet (it answers 404 or 405) is asked with the `GET` from then
  on, so self-hosted and older platforms keep working.

## [0.24.0] — 2026-10-21

### New: `agent_config()` runs without a DecimalAI key

- With no `DECIMAL_API_KEY` / `DECIMALAI_API_KEY` set and `decimalai.init()` never called, every
  `agent_config()` (`decimalai`, `openai_agents`, `pydantic_ai`, `adk`, `anthropic`) runs keyless
  instead of raising `DecimalConfigError`. Its prompt is `fallback=`, which is now optional (without
  one, the instructions are the skill list alone), and `prompt_source` is the new
  `"fallback (no key)"`.
- Each run's skill list is the skills in `.decimal/skills.toml` plus at most two public registry
  skills for the run's message, from the registry's anonymous search: among its first five
  results, ones whose safety review passed, that have a benchmark, and that share a word with the
  message. A search slower than five seconds is dropped and the run lists the project's skills.
- When the model loads a listed registry skill it is added to the project, through the same engine
  as `decimalai skills add` and anonymously, pinned to the version served in `.decimal/skills.toml`
  and `.decimal/skills.lock`; one stderr line names it, and later runs read it from disk. A skill
  whose safety review is no longer clean, or whose text is longer than the 24,000 characters one
  load may return, is not added and not listed again by that process.
- Nothing else is sent: no traces, routing decisions or prompt reads. Only the registry search and
  its public install routes are called.

### New: adding a key connects the project

- With a key, the first `agent_config()` of an agent in a git checkout with something to connect
  (skills in `.decimal/skills.toml`, or an agent the call created) assigns those skills to the agent
  at the versions the lock pins and writes `.decimal/link.toml` (the key's organization and
  workspace). Commit it: in a project that has it, `agent_config()` with no key raises
  `DecimalConfigError` naming the organization, so a deploy that lost its key fails at startup.
  The prompt in your code is never saved to DecimalAI.

### Changed: an agent name the workspace has not seen is created

- `agent_config()` no longer raises `AgentNotFoundError` for an unknown name: it creates the agent
  (`POST /api/v1/agents`, no prompt) and says so on stderr. A misspelled name now makes a new agent.

## [0.23.0] — 2026-10-21

### Changed (breaking): Anthropic Messages API agents get their prompt and skills from `agent_config()`

- **New:** `decimalai.anthropic.agent_config(name, fallback=..., on_unavailable="continue")`. Open
  one run per user message, `with support.run(question, variables=values) as run:`, and hand the
  SDK's Tool Runner `system=run.system` (the agent's saved prompt with its `{{variables}}`
  filled from `variables`, then the skill list routed on the message) and
  `tools=[*your_tools, *run.tools]` (`load_skill`). A hand-written `client.messages.create()` loop
  takes `run.tool_params` instead and answers each `tool_use` block with `run.tool_result(block)`,
  which returns `None` for your own tools. `async with` gives async tools for `AsyncAnthropic`,
  and `await run.atool_result(block)`. `support.run()` itself calls no model. On Anthropic the
  model can fetch a skill's text mid-turn for the first time.
- Each run is one trace filed under the DecimalAI agent, with its prompt version and the skills
  offered and loaded; `on_trace=fn` is called with each finished trace before it is sent.
  `agent_config()` turns on Anthropic tracing (OpenInference's instrumentor) on the same pipeline
  as `init(anthropic=True)`, the global tracer provider, and sends only its runs. A Claude call
  made outside one is held back, even under the app's own request span, and so is anything else
  that reaches that exporter outside a run. `init(anthropic=True)` sends every Claude call, and
  `init(otel=True)` the app's spans. Set up tracing first: the app's own global tracer provider,
  and `decimalai.init(otel=True)` or `init(crewai=True)`, go before the first `agent_config()`, as
  before `init(anthropic=True)`. OpenTelemetry sets the global provider once. When the instrumentor was turned on outside DecimalAI (the app, Phoenix,
  Langfuse), the runs are still traced, as long as that tracing sends its spans to the global
  tracer provider, and a run that got none of its calls says so. `decimalai.flush()` waits a few
  seconds at most for a run that closed while its routing decision was still on its way, and so
  does interpreter exit.
- **Chats:** `chat = support.conversation(variables=values)`, then `with chat.run(question) as run:`
  for each message. A conversation keeps the system blocks and tool definition its first message
  got, byte for byte: Anthropic answers HTTP 400 when either changes once a thinking block is in
  the history. A prompt saved or a skill assigned later reaches the next conversation.
  `chat.state` is the conversation as JSON-ready data, and `support.conversation(state=saved)`
  resumes it in another process. Every message is still routed on its own text: for an agent whose
  list is cut to fit, the skills a later message picks that the chat has not shown ride in that
  message's user turn, `run.message`, which a chat sends instead of its own user dict. Each
  `load_skill` names the routing decision that showed its skill, whichever message that was,
  because the platform serves a public-registry skill only to a decision that offered it.
- `cache_control=` is the prompt-caching breakpoint DecimalAI puts on `run.system`, at its end
  and, when later runs share the prompt but not the list, after the prompt (two of a request's
  four): `{"type": "ephemeral"}` by default, `None` for none.
- **New extra:** `pip install "decimalai[anthropic]"` installs `anthropic>=1.13.0` and
  `openinference-instrumentation-anthropic>=3.0.3`. `[all]` includes it.
- `decimalai init --framework anthropic` writes a project in this shape. Anthropic had no
  template before.
- **Removed:** `decimalai.anthropic.instrument(enable_skill_loader=True)` and the patches of
  `Messages.create()`, `.stream()` and `.parse()` (sync and async) behind it, which put a skill menu
  (and, when routing ranked one, the top skill's text) into the `system` of every request any
  Anthropic client in the process made; `skill_system()`; and `get_current_routing_id()`.
  `instrument()` is now a stub that raises `TypeError` naming `agent_config()`.

Migration:

```python
# before
from decimalai.anthropic import instrument
instrument(enable_skill_loader=True, agent_name="support")
response = client.messages.create(model=MODEL, max_tokens=1024, system=BASE, messages=messages)
# or: system=skill_system(BASE, query=question)

# after
from decimalai.anthropic import agent_config
support = agent_config("support", fallback=BASE)
with support.run(question) as run:
    response = client.beta.messages.tool_runner(
        model=MODEL, max_tokens=1024, system=run.system, tools=[*my_tools, *run.tools],
        messages=[{"role": "user", "content": question}],
    ).until_done()
```

A chat that sent its history with every request keeps one `support.conversation()` beside that
history and opens `chat.run(question)` for each message.


### Fixed: the OpenTelemetry exporter

- A message that answers a tool call is recorded as a `tool` message. OpenInference's Anthropic
  instrumentor records Anthropic's `tool_result` as a `user` message carrying a `tool_call_id`, so
  a skill's text that the model loaded read as if the user had typed it. Any message with a
  `tool_call_id` is now `tool`.
- A `agent_config()` run no longer registers the system text the model saw as the agent's manifest
  prompt. That text has the placeholder values filled in and the skill list appended, so the
  manifest showed a changed prompt whenever a value or the skill list changed. The run's record
  already names the saved prompt's version.
- `init(otel=True)` beside a provider's tracing no longer sends each trace twice.
  `init(anthropic=True)`, `init(openai=True)` and `init(google=True)` added a second DecimalAI
  exporter to a tracer provider that `init(otel=True)` had already given one. They now use that
  one.
- A run span's `decimal.session_id` becomes the trace's `session_id`. Anthropic runs set it to
  their conversation's id, so a chat's messages group together.
- `messages.count_tokens()` and the other requests the Anthropic SDK traces itself without a
  model call (anthropic 1.14 and later) are no longer recorded as LLM calls.


## [0.22.2] — 2026-10-21

### Fixed

- **`init(crewai=True)` no longer drops CrewAI's Claude calls** (anthropic 1.14 and later, a
  regression in 0.22.1). When OpenInference's Anthropic instrumentor was already on, for example
  turned on onto another tracer provider, CrewAI's init path recorded it as bound to CrewAI's
  provider anyway. That provider's exporter then dropped the SDK's own spans of every Claude call,
  which were the only record it got.
- **A plain Anthropic request keeps 0.22.0's record again** (anthropic 1.14 and later, under
  `init(anthropic=True)`). 0.22.1 dropped the SDK's span of `messages.create()` along with the
  duplicates of a streamed call, so each call lost the request's `max_tokens`, recorded the dated
  response model, and the agent's manifest changed on upgrade. Only the SDK's spans outside
  OpenInference's are dropped now. They take what was recorded under them with them (an HTTP
  client's spans, which were left as a trace with no model call). The drop also applies where
  OpenInference's record of the same calls is in the trace, as when another tool turned the
  instrumentor on, and it stops once the instrumentor is turned off or bound elsewhere.
- **Under trio, a routing call that raises `TypeError` is made once.** The fallback for
  anyio < 4.1 caught any `TypeError`, including one the call itself raised, and made the call
  again with anyio's older keyword.

## [0.22.1] — 2026-10-21

### Fixed

- **A streamed Anthropic call is one call again, not two with doubled tokens** (anthropic 1.14
  and later, under `init(anthropic=True)`). The SDK traces each request itself, without the
  messages, beside OpenInference's span of the same call. 0.22.0 merged the two when the SDK's
  span sits inside OpenInference's, as it does for `messages.create()`. For
  `client.messages.stream()` they are siblings instead: the request goes out after
  OpenInference's span stops being current. So a streamed call was counted twice inside a run,
  and outside one it was sent as two traces, one of them empty. Where DecimalAI turned
  OpenInference's Anthropic instrumentor on, the SDK's own call spans are now dropped, which is
  the record anthropic 1.13 gave. Elsewhere they are kept, since they may be the only record.
- **An async `load_skill` no longer cancels its run's routing decision.** A load waits up to 2 s for
  its run's decision, which is recorded in the background. In an async run that wait was
  `asyncio.wait_for()` around the decision itself. When it timed out with the decision still
  queued (the pool busy with other runs), the decision was cancelled, and that run's trace never
  got it. Now the load stops waiting and leaves the decision running, and the wait holds no
  thread. This affected async runs of the OpenAI Agents, Pydantic AI and Google ADK
  `agent_config()` bindings.
- **Async runs work without an asyncio event loop.** Under trio, the routing and the skill loads
  now go to anyio's worker thread, and a cancelled run returns at once rather than after its
  thread. Before, the routing failed quietly, and the run had no skills.
- **`agent_config()` no longer switches DecimalAI back on after `init(enabled=False)`.** The kill
  switch leaves no client, and `decimalai.agent_config()` and the OpenAI Agents, Pydantic AI and
  Google ADK ones took that to mean the SDK was never initialized. They then called
  `decimalai.init()` again from the environment, which turned DecimalAI back on for the whole
  process. They now initialize only a process that never called `init()`. Under the kill switch,
  `agent_config()` asks DecimalAI nothing: the agent runs on its `fallback=` text, and with no
  fallback `agent_config()` raises `RuntimeError` saying to pass one.

## [0.22.0] — 2026-10-21

### Fixed

- **Claude Agent SDK: a skill whose body Claude Code rewrote is still its exact version.**
  Claude Code rewrites a skill's body before the model reads it. It fills `$ARGUMENTS`, `$0`,
  `$1`, ... with the words of the `Skill` call's `args` (0-based, and with the empty string when
  the call has none), drops the backslash from `\$1`, and fills `${CLAUDE_SKILL_DIR}`,
  `${CLAUDE_SESSION_ID}`, `${CLAUDE_PLUGIN_ROOT}` and `${CLAUDE_PROJECT_DIR}`. The hook named a
  version by hashing the delivered body against the lock, so any body that changed matched
  nothing, and its activation went out with the skill but no `version_id`. The prod prober found
  this on 2026-10-20: `support-reply-format` quotes a `$12` fee, and a 13-word `args` replaced it
  with the 13th word. Now, when the delivered body is no version's, the hook redoes Claude Code's
  rewrite on the locked body and names that version only if the result is the delivered body byte
  for byte. The installed `SKILL.md` is read for this, and counts only while its body is still the
  locked one. A body that does not match still names no version; it is never guessed.
  - The rules were read from the bundled CLI (claude-agent-sdk 0.2.166, Claude Code 2.1.299) and
    checked against it: 226 `args` strings and 13 bodies recorded with the local stub, and one
    claude-haiku-4-5 run. Claude Code splits `args` into words with its own bash parser (quotes
    group words, `#` starts a comment, `;` and `|` end the list). DecimalAI follows that split; it
    matched all 60 realistic `args` held out from writing it. A split it gets wrong costs the
    activation its version, never gives it a wrong one.
  - Not reproduced, so such a body still names no version: `${CLAUDE_EFFORT}`,
    `${CLAUDE_PLUGIN_DATA}` and inline shell (`` !`cmd` ``), whose values only the CLI saw; and a
    cached older version loaded with arguments after `decimalai skills update` (the file on disk
    is then the newer version).
  - Args appended to a body with no placeholder are taken off when they start with `!` too
    (Claude Code escapes it as `\!`), and a call without args no longer strips a body's own last
    line when that line starts with `ARGUMENTS:`.
- **Plain Anthropic tracing keeps the prompt and the completion on anthropic 1.15 and later.**
  anthropic 1.15 traces its own API calls, and by default its span leaves the messages out
  (`content_mode` is `metadata_only`). Under `decimalai.init(anthropic=True)` each call then
  arrives as two spans, the SDK's inside OpenInference's, and DecimalAI kept the inner one as the
  LLM call so that a stacked pair counts once. The trace then had no `user_input_preview` or
  `final_output_preview`, its call had no `rendered_input` or `output`, and the agent's manifest
  got no system prompt. With anthropic 1.13 the same run was complete. The Claude prod prober,
  which pins anthropic 1.15.0, found it on 2026-10-20. This was not a privacy default:
  OpenInference records the messages, and DecimalAI dropped them. Now a call span with no
  content takes it from the span around it, when that span wraps this one call only.
  - The conformance `anthropic` driver now gives the client its own TracerProvider, so the SDK's
    spans reach the driver's exporter as they reach the global provider in production. Before,
    they went elsewhere and the driver stayed green on anthropic 1.15.0. With them, it fails C4,
    C8, C9, C14, C19 and D1 without the fix, and passes with it.

- **One lost packet no longer costs an agent its skill.** `SkillRouter` gave every request one
  attempt, with 1 s to open the connection. The operating system re-sends a lost first packet
  after about 1 s, so a single dropped packet failed the call. Inside a turn that is silent:
  `load_skill` tells the model the skill is unavailable, and the agent answers without it. On
  2026-10-20 the OpenAI tutorial's skill load failed this way in 1.2 s while the platform was
  serving other requests normally. Now:
  - A connection that could not be opened is retried once, for any request (nothing reached the
    platform). The connect budget for in-turn calls (`/skills/route`, `/skills/menu`, skill
    bodies) is 2 s instead of 1 s. An unreachable platform now costs about 4 s per call instead
    of 1 s; the circuit breaker still opens after three failed calls.
  - A dropped connection or a read timeout is retried once for requests that are safe to
    repeat: GETs, `assign_skill` and `unassign_skill`. An in-turn read gets a 2 s budget for
    the retry. Routing requests are not retried after a read timeout (a slow route falls back
    to the agent's menu), and the menu fallback reads once.
  - Calls share one connection pool per process instead of opening a new connection each time.
    A run's later calls skip the TCP and TLS handshake (0.59 s → 0.32 s per call from Indonesia
    in the live check).
  A call that fails both attempts still counts once in `routing_status()`.

### Fixed: a saved prompt broke open Claude chats

Claude rejects a conversation whose system prompt or tool definitions changed once a thinking
block is in its history (HTTP 400, "The block is bound to a different conversation"), and
Claude 5.x models think by default. Every `agent_config()` rebuilt the prompt and skill list per
run, so a version saved in the dashboard, a skill assigned or removed, or a cut list picked
again broke the next message of every open Claude chat. Reproduced live on `claude-haiku-5-5`
for the four below.

- **`decimalai.agent_config()`:** new `support.conversation(variables=, state=)`. Each
  `chat.run(message)` returns a `Run` whose `system` and `tool_spec` are the first run's for the
  whole chat; `chat.state` is JSON that continues it in another process. `support.run()` is
  unchanged, for one-message runs and providers without the rule.
- **Pydantic AI:** on a Claude model, a run given `message_history=` shows the instructions and
  `load_skill` of that conversation's first run. The copy travels in the first request's
  `metadata` inside `result.all_messages()`. No change to your code. (Pydantic AI 2.56+ retried
  the 400 by dropping the reasoning, with an `AnthropicStaleThinkingBlockWarning`.)
- **Google ADK:** on a Claude model, a session keeps its first invocation's instruction and
  `load_skill`. `DecimalAIPlugin` keeps the copy in the session's state
  (`_decimalai_conversation`), so any process serving the session uses it; without the plugin
  the copy is the process's own.
- **OpenAI Agents SDK (Claude through LiteLLM):** not fixed; the instructions are given no
  conversation to keep. A warning says so once when a Claude chat sends thinking back, and the
  docs give two settings that avoid the 400.
- Later runs of a kept conversation are still routed on their own message for the record; with
  a list cut to fit, they and their loads name the decision the list came from. A newer prompt
  or list reaches the next conversation. Other models behave as before.
- Each run's `load_skill` names are now fixed for the whole run, so a routing decision landing
  mid-run no longer changes the tool between one run's model calls. `Run.tool_spec` names the
  skills on that run's list; when the list is cut to fit it still takes any name, so a skill
  the cap left off can be loaded.

## [0.21.0] — 2026-10-20

### Changed (breaking): `load_agent()` is now `agent_config()`, and each message is a `Run`

The function never loaded an agent: you build your own, and it returns DecimalAI's half of
it. The names below are the ones the Anthropic and LangChain releases will use too.

- **`load_agent()` is `agent_config()`** in `decimalai`, `decimalai.openai_agents`,
  `decimalai.pydantic_ai` and `decimalai.adk`, with the same arguments and the same result.
  `load_agent` still imports; calling it raises `TypeError` naming `agent_config()`.
- **`decimalai.adk.DecimalaiPlugin` is `DecimalAIPlugin`**; the old name raises `TypeError`
  naming the new one.
- **The neutral config starts a run per user message.** `support.run(message, variables=...)`
  returns a `Run` (`decimalai.Run`) with `system`, `tool_spec` and `load_skill(name)`. They
  replace `support.system(message, context=...)`, `support.tool_spec` and
  `support.load_skill()`, which now raise `AttributeError` saying where they went. A run serves
  its own `load_skill` calls from any thread or task; before, a load was served against the
  latest `system()` of the thread or task that called it.
- **`variables=`** is the parameter for the prompt's `{{name}}` values, and a
  `MissingPromptVariable` says so. The framework modules keep their framework's own source:
  `Runner.run(context=...)`, Pydantic AI's `deps`, ADK's session state.
- **`prompt_source`** (and the `decimal.prompt.source` trace attribute) says what happened:
  `"decimalai"`, `"decimalai (cached copy)"`, `"fallback (unreachable)"` and
  `"fallback (none saved)"`, which were `"decimal"`, `"decimal (cached copy)"`, `"fallback"`
  and `"code"`.
- `decimalai init --framework openai-agents`, `pydantic-ai` and `adk` write the new names.

Migration:

```python
# before
from decimalai.openai_agents import load_agent
from decimalai.adk import DecimalaiPlugin, load_agent
support = decimalai.load_agent("support", fallback=BASE)
system = support.system(question, context=customer)
tools = [*my_tools, support.tool_spec]
text = support.load_skill(name)

# after
from decimalai.openai_agents import agent_config
from decimalai.adk import DecimalAIPlugin, agent_config
support = decimalai.agent_config("support", fallback=BASE)
run = support.run(question, variables=customer)
system, tools = run.system, [*my_tools, run.tool_spec]
text = run.load_skill(name)
```

### Fixed

- **Claude Agent SDK: one LLM call per model request.** The Claude Code CLI streams one API
  request as several `AssistantMessage`s, one per content block (thinking, text, each tool use),
  all carrying the request's `message_id` and the same `usage`. Each was recorded as its own LLM
  call, so a two-request tool-using run showed five calls, input and cache tokens repeated per
  message (46 input recorded against 18 used in the measured run), and output tokens
  under-reported (17 against 194: the stream reports a request's output count only as it starts). Messages sharing an id are now one
  call: input and cache counts are taken once, exactly as the request reported them; output is
  the run total from the `ResultMessage`, shared across the requests by how much each one
  generated, so the calls add up to the run. The platform estimates cost from these token
  counts, so Claude Agent SDK costs were understated too. When this ships, drop the "Known
  issue in SDK 0.20.0 and earlier" caveat from the docs' Claude Agent SDK page.

## [0.20.0] — 2026-10-20

### Changed (breaking): Google ADK agents get their prompt and skills from `load_agent()`

- **New:** `decimalai.adk.load_agent(name, fallback=..., on_unavailable="continue")` returns
  `instruction`, an ADK instruction provider for `LlmAgent(instruction=...)`: the agent's saved
  prompt (`{{placeholders}}` filled from the session's state), then the skill list routed on the
  invocation's message. Its `tools` is `load_skill`, limited to the agent's skills: ADK agents
  can fetch a skill's text mid-turn for the first time. Each invocation is routed once, on its
  own message, the way OpenAI Agents runs are. Built only on ADK's public instruction and tool
  APIs.
- `DecimalaiPlugin()` goes in `App(plugins=[...])`, ADK's own place for plugins. An invocation
  whose agent has `load_agent()`'s instruction is one trace filed under that DecimalAI agent,
  with its prompt version, placeholder names and the skills offered, loaded and delivered.
  `load_skill`'s results are in the trace's model inputs.
- **Removed:** `decimalai.adk.instrument()`, `init(adk=True)` and the `Runner.__init__` patch
  behind both, which added the plugin to every runner in the process; the plugin's skill
  injection (a menu and a body pasted into `system_instruction`); and its `enable_skill_loader`
  and `enable_load_skill_tool` parameters. `DECIMAL_AUTO_TRACE=adk` now logs a warning that
  says to add the plugin, and traces nothing.
- An agent that carries ADK's own `SkillToolset`, or another tool named `load_skill`, gets no
  DecimalAI skills, with one warning.
- `decimalai init --framework adk` writes the new shape.

Migration:

```python
# before
decimalai.init(adk=True, agent_name="support")
agent = LlmAgent(name="support", model=MODEL, instruction=BASE, tools=[lookup_order])
runner = InMemoryRunner(agent=agent)

# after
from decimalai.adk import DecimalaiPlugin, load_agent
support = load_agent("support", fallback=BASE)
agent = LlmAgent(name="support", model=MODEL, instruction=support.instruction,
                 tools=[lookup_order, *support.tools])
runner = InMemoryRunner(app=App(name="support", root_agent=agent, plugins=[DecimalaiPlugin()]))
```

### Fixed: OpenAI Agents traces record OpenAI's cached input tokens

- Each model call's `cache_read_tokens` now carries the cached-input count OpenAI reports
  (`usage.input_tokens_details.cached_tokens`), so the trace's `total_cache_read_tokens` is no
  longer always null. It is a subset of `input_tokens`, as OpenAI counts it.
- On the Responses API (the default model) a reported 0 is recorded as 0, a measured cache miss.
  On chat-completions models, LiteLLM, and streamed responses only the span's usage is available,
  and `openai-agents` writes 0 there when the provider reported nothing; those record a positive
  count only, and leave 0 as not reported.

### Changed: a failed skill route serves the agent's menu instead of no skills

- When `POST /api/v1/skills/route` times out or fails with a 500 or 504, the SDK asks once for the
  agent's own menu (`GET /api/v1/skills/menu`) and the turn gets the agent's skills, unranked,
  instead of none. Before, the agent answered without skills and only the trace showed it. This
  covers every adapter that routes through `SkillRouter.build_prompt_fragment`, including
  `load_agent()`.
- The extra request has its own 2 s read budget and does not wait out a `Retry-After`, so a failed
  route costs a turn at most 2 s more. It is not made after a 429 or 503 (the platform is shedding
  load), a connection failure, or while the circuit breaker is open.
- After a fallback, routes from the same host and API key are skipped for 30 s and turns go
  straight to the menu, so they do not each wait out the route's timeout again.
- `routing_status().menu_fallbacks` counts the turns served this way. They had their skills, so
  they do not make `healthy` False; a rising count says routing itself is failing.

## [0.19.0] — 2026-10-20

### Changed (breaking): Pydantic AI agents get their prompt and skills from `load_agent()`

- **New:** `decimalai.pydantic_ai.load_agent(name, fallback=..., on_unavailable="continue")`
  returns a Pydantic AI capability for `Agent(capabilities=[...])`. Its instructions are the
  agent's saved prompt (`{{placeholders}}` filled from the run's `deps`), then the skill list
  routed on the run's prompt; its toolset is `load_skill`, limited to the agent's skills; and its
  `wrap_run` opens one DecimalAI run span per run, so a run's model calls are one trace filed under
  the DecimalAI agent, whatever the `Agent` or `init(agent_name=...)` is called: under
  `Agent.instrument_all()`, Pydantic AI's own run span is the trace's root, and it is named for the
  DecimalAI agent too. Every run is routed on its own prompt, the way OpenAI Agents runs are.
  Built only on Pydantic AI's capability API.
- **Removed:** `decimalai.pydantic_ai.instrument()` and the three patches behind it
  (`Agent.__init__` twice, `Agent.iter`): the skills instructions function and `load_skill` it
  added to every Agent in the process, the `decimalai_load_skill` rename, the run span it opened
  around every run, and `get_current_routing_id()`. Tracing is DecimalAI's OpenTelemetry exporter:
  `decimalai.init(otel=True)` with `Agent.instrument_all()`, or a provider instrumentor
  (`decimalai.init(openai=True)`).
- An agent that also has the Pydantic AI harness's `Skills` gets no DecimalAI skills from the
  capability, with one warning. An agent with another tool named `load_skill` fails its run with
  Pydantic AI's own error.
- The harness's observed `Skills` (`decimalai.pydantic_ai_harness.skills()`) needs no
  `instrument()` either: with `init(otel=True)` and `Agent.instrument_all()`, each run's skill
  catalog and every load go on that run's trace.
- `decimalai init --framework pydantic-ai` writes the new shape.

Migration:

```python
# before
from decimalai.pydantic_ai import instrument
instrument(enable_skill_loader=True)
agent = Agent(model, name="support", system_prompt=BASE, tools=[lookup_order])

# after
from decimalai.pydantic_ai import load_agent
support = load_agent("support", fallback=BASE)
agent = Agent(model, name=support.name, tools=[lookup_order], capabilities=[support])
```

### Changed (breaking): `decimalai.load_agent()` returns the agent's prompt and skills

- `decimalai.load_agent(name, fallback=..., on_unavailable="continue")` returns an `AgentConfig`
  that works like `decimalai.openai_agents.load_agent()`, for code that calls a model itself:
  `system(message, context=...)` is this turn's system text (the saved prompt with its
  `{{placeholders}}` filled from `context`, then the skill list routed on `message`), `tool_spec`
  is the `load_skill` tool as `{name, description, parameters}`, and `load_skill(name)` returns a
  skill's text. `prompt`, `prompt_version`, `prompt_hash`, `prompt_source`, `variables` and
  `skill_names` describe what it holds. Inside an OpenTelemetry run, each turn's record (prompt
  version, placeholder names, skills offered and loaded) goes on that run's trace.
- **Removed:** the prompt-only `AgentConfig` it returned before (`system_prompt`,
  `version_number`, `content_hash`, `is_fallback`, …) and `load_agent()`'s `version=` and
  `cache_ttl_seconds=`. `support.prompt` is what `config.system_prompt` was, except that it is
  the `fallback=` text when no prompt is saved.
- `decimalai init` files and the Support project read `support.prompt`.
- `decimalai.MissingPromptVariable` is importable from the top level.
- The OpenTelemetry exporter keeps DecimalAI's own record attributes on the exported span:
  `decimal.agent` and `decimal.prompt.*` (version, hash, placeholder names, never their values).

Migration:

```python
# before
config = decimalai.load_agent("support")
agent = create_agent(model, tools=tools, system_prompt=config.system_prompt)

# after
support = decimalai.load_agent("support")
agent = create_agent(model, tools=tools, system_prompt=support.prompt)
```

### Fixed: a refusing platform gets fewer retries, spread out

- A retry after a 429 or a 502/503/504 now waits a random time under a ceiling that doubles
  (1 s, 2 s, 4 s, capped at 8 s), on top of any `Retry-After`, instead of exactly 1, 2 and 4 s.
  Processes refused at the same moment no longer come back at the same moment.
- When a manifest registration is refused, the background sender's re-registration makes one
  request per step instead of running the client's own retries inside each step, and waits
  before its first step. One trace whose registration stays refused now sends at most 9
  registrations, down from 24 on most adapters, 32 on the generic tracer and 72 on LangChain.
  The steps still span 31-62 s, long enough to bridge a backend restart.
- The generic tracer and the LangChain adapter no longer repeat a registration that the client
  has already retried (429, 502-504) or that a retry cannot fix (other 4xx, a plan quota).

### Added: assign a skill to an agent, and create it restricted, from `SkillRouter`

- `SkillRouter.assign_skill(agent_name, skill_id, pin_version_id=None)` assigns one of your
  skills, or a public registry skill, to one agent (`POST /api/v1/agents/{name}/skills/{id}`).
  Assigning again updates the pin. `unassign_skill(agent_name, skill_id)` removes it (with a key
  that has admin permission). Before, this took a raw REST call.
- `create_skill(..., offer_scope="restricted")` creates a skill offered only to the agents it
  is assigned to, in one call, so it is never offered org-wide in between. Against an older
  backend, which ignores the field, it follows up with `update_skill(offer_scope=...)`, the
  call you used to make yourself.
- `get_trace()`'s type lists the skill fields the API returns. `skills_delivered` holds names
  only; the delivered versions and where each body sits in the prompts are
  `skills_delivered_versions` and `skills_delivered_sites` (older backends mixed them into
  `skills_delivered`).

## [0.18.0] — 2026-10-20

### Changed (breaking): OpenAI Agents SDK agents get their prompt and skills from `load_agent()`

- **New:** `decimalai.openai_agents.load_agent(name, fallback=..., on_unavailable="continue")`
  returns `instructions` (the agent's saved prompt, with `{{placeholders}}` filled from
  `Runner.run(context=...)`, then its skill list) and `tools` (`load_skill`, limited to the
  agent's skills), which you pass into your own `Agent(...)`. Every run is routed on its own
  latest message (read from `RunContextWrapper.turn_input`; without it, a fixed order and one
  warning): the first run before its model call, later runs from a local copy while their own
  decision is recorded in the background, and an agent whose menu is cut to fit before every
  model call. The prompt is re-read in the background at most once a minute. The prompt
  version, its placeholder names (not values) and any skill outage are on the agent's span,
  and the trace is filed under the `load_agent()` name. An unknown agent name raises.
- **Removed:** every patch on the Agents SDK — `Agent.__init__`, `Agent.get_system_prompt`,
  `Agent.get_all_tools`, `agents.run_internal.turn_resolution.check_for_final_output_from_tools`
  and the sandbox `Skills.load_skill` / `Skills.instructions`. They gave every agent in the
  process skills and relied on SDK internals that may change in any patch release.
- `init(openai_agents=True)` and `instrument()` now trace only. `openai_agents.instrument()` no
  longer takes `enable_skill_loader`, and `init()`'s `skills=` applies to the `langchain`, `adk`
  and `crewai` flags only.
- DecimalAI's skills turn off for one agent, with one warning, when its `tool_use_behavior`
  is `"stop_on_first_tool"` (a skill's text would become the answer), it loads skills with the
  sandbox `Skills` capability, it has another tool named `load_skill`, or its instructions are
  `support.instructions` but its tools leave out `*support.tools`. The prompt still runs.
- The tool's kill switch still works: with `DECIMALAI_LOAD_SKILL_TOOL=0` or
  `init(load_skill_tool=False)`, the text of the skills picked for each run's message goes into
  the instructions instead (`inject_skill_body`, which defaults to on once the tool is off).
- `init(enabled=False)` after `load_agent()` stops routing and skills for that config; the
  prompt it read keeps running.
- `init(openai_agents=True)` and `instrument()` read the project's own `SKILL.md` files (and
  sync the ones you wrote) only when asked: `disk_sync=True`, `skill_dirs=`, or the harness
  skill authority.
- `sandbox_skills()` still records what it lists and loads, in its own `Skills` subclass; a
  plain `Skills(...)` is no longer observed.
- `decimalai init --framework openai-agents` writes the new shape.

Migration:

```python
# before
decimalai.init(openai_agents=True, agent_name="support")
agent = Agent(name="support", instructions=BASE_INSTRUCTIONS, tools=[lookup_order])

# after
from decimalai.openai_agents import load_agent

support = load_agent("support", fallback=BASE_INSTRUCTIONS)
agent = Agent(name=support.name, instructions=support.instructions,
              tools=[lookup_order, *support.tools])
```

### Removed (breaking): what only existed to ease the move from older releases

- **`install()`**, the deprecated alias of `instrument()`, in all nine framework modules
  (`adk`, `anthropic`, `autogen`, `claude_agent_sdk`, `langchain`, `llamaindex`,
  `openai_agents`, `otel`, `pydantic_ai`). Call `instrument()`.
- **The 0.14 disk verbs**, deprecated since 0.15. There is one way a registry skill reaches
  disk: `decimalai skills add` (`router.export(name)` in Python).

  | removed | use |
  |---|---|
  | `decimalai skills export <ref>`, `decimalai skills install <ref>` | `decimalai skills add <ref>` |
  | `SkillRouter.install()`, `install_skill()`, `export_to_disk()` | `router.export(name)` |
  | `SkillRouter.pull_missing()` | `decimalai skills install` |
  | `SkillRouter.pull_skill()` | `router.preview(name)` |
  | `export(agents=..., scope=...)` | nothing: there is one root, `.agents/skills` |
  | `decimalai.disk_export` (`export_skill_to_disk()`, `export_skills_to_disk()`, `AGENT_PATHS`) | `decimalai skills add` |

  `decimalai skills install` with no name is unchanged; its hidden 0.14 options `--agent`,
  `--scope` and `--out` are gone.
- **The version 1 lock fallback.** `router.export()` and `router.update_skills()` refuse a
  project whose `.decimal/skills.lock` decimalai 0.14 wrote, as every `decimalai skills`
  command already did, and name the fix: run `decimalai skills migrate` once.
- `SkillRouter.search_registry`, a second name for `search()`.
- `skill_router.should_auto_pull_to_disk()`, which nothing called, and the one-time warning
  that `instrument(disk_sync=True)` no longer writes skills to disk. `disk_sync` decides
  whether the project's own `SKILL.md` files are read and synced; it never wrote registry
  skills in 0.15 or later.
- **`project=`**, deprecated since 0.10.0 and never read by the platform (traces are scoped
  by the API key; group them with workspaces): on `decimalai.init()`, `DecimalAIClient()`, the
  LangChain `CallbackHandler`, ADK's `DecimalaiPlugin()`, and the Claude Agent SDK's
  `trace_stream()` and `traced_query()`, plus the CLI's hidden `--project` option.
  (`decimalai init --project <dir>`, which writes a Support project, is unchanged.) The trace
  schema keeps its `project` field, unset.
- `annotate_trace()`'s `text=` (pass `notes=`), and `annotation_type=` and `span_id=`, which
  the endpoint never accepted.
- `decimalai.skills.detect_skill_activations()`, the deprecated alias of
  `detect_skills_present_in_prompt()`: matching prompt text shows a skill was present, not
  that it was activated.

## [0.17.0] — 2026-10-19

### Changed: `init()` is the default agent name and API key

- `init(agent_name=...)` (or the new `DECIMAL_AGENT_NAME`) is now the agent name wherever
  one is not given: every adapter's `instrument()`, `decimalai.start_trace()`,
  `@decimalai.trace` (before the function's name) and `SkillRouter`. Before, only the
  adapters switched on in the same `init()` call saw it, so a later `instrument()` or a
  `start_trace()` filed traces under another name and routed without the agent's skills.
- `SkillRouter()` no longer needs `api_key=`: it takes `init()`'s key (and its `base_url`),
  then `DECIMAL_API_KEY` / `DECIMALAI_API_KEY`.
- **OpenAI Agents:** a DecimalAI agent name (from `instrument(agent_name=)`, `init()` or
  `DECIMAL_AGENT_NAME`) now wins over `Agent(name=...)` for both the trace and routing, as
  `instrument()`'s docstring always said; with none, `Agent(name=)` is used as before. A name
  given together with `agent=` applies to that agent only. An INFO line says so once when the
  two names differ. Pydantic AI keeps its documented rule (`Agent(name=)` first).

### Changed: `decimalai init` files name the agent once

- A generated `agent.py` assigns `AGENT_NAME` once and passes it to
  `decimalai.init(agent_name=AGENT_NAME)`; `instrument()`, `load_agent()` and the
  framework's own `Agent(name=...)` read it from there. Before, the name was written in
  up to four places, and renaming the agent in one of them filed traces under the old
  name with no error. The ADK file derives its node name from `AGENT_NAME` when it runs.
- Because the name now reaches `init()`, its check for a near-miss agent name (a likely
  typo of an existing agent) runs at startup: one extra `GET /api/v1/agents` when
  `verify` is on.

### Fixed

- **LangChain:** a tool's result is recorded as what the tool said. From a LangGraph
  tool node (`create_agent`, `create_react_agent`) the output is a `ToolMessage`, and the
  record held its repr (`content='...' name=... tool_call_id=...`).
- **LangChain:** an LLM call from a chat model that names no model in its invocation
  params (a custom model class, or a wrapper that drops the field) is recorded under the
  model's class name. Before, it was recorded with no model name and the platform
  rejected the whole trace.

### Deprecated (unchanged, and kept one release longer)

The 0.14 disk verbs (`decimalai skills export <ref>`, `decimalai skills install <ref>`,
`SkillRouter.install()`, `install_skill()`, `pull_missing()`, `export_to_disk()` and the
`disk_export` writers) and the version 1 lock fallback still work in 0.17.0, with the same
warning. The 0.16.0 notes said they would stop working in 0.17; they now stop working in
0.18, and the warnings say so.

## [0.16.0] — 2026-10-18

### Added: native mode — a framework's own skill loader, seen by DecimalAI

Eight frameworks load the skills `decimalai skills add` installed with a loader of
their own. Each now has a one-line helper that points that loader at
`.agents/skills`, and DecimalAI records every skill the loader hands the model as an
activation carrying the exact skill id and version id of the bytes the model
received. Each helper is in its framework's module (`import decimalai.adk` first):

| framework | helper |
|---|---|
| Claude Agent SDK | `ClaudeAgentOptions(plugins=[decimalai.claude_agent_sdk.skills_plugin()])` |
| Google ADK | `SkillToolset(skills=decimalai.adk.skills(), ...)` |
| CrewAI | `Agent(skills=decimalai.crewai.skills(), tools=decimalai.crewai.skill_tools())` |
| OpenAI Agents (sandbox) | `SandboxAgent(capabilities=[Shell(), decimalai.openai_agents.sandbox_skills()], ...)` |
| Deep Agents | `create_deep_agent(model, **decimalai.deepagents.skills())` |
| Microsoft Agent Framework | `Agent(..., context_providers=[decimalai.agent_framework.skills()])` |
| Pydantic AI harness | `Agent(model, capabilities=[LocalWorkspace(project), decimalai.pydantic_ai_harness.skills(project), FileSystem(), Shell()])` |
| Strands | `Agent(plugins=[decimalai.strands.skills()])` |

- **The version is the one the model received, not the one on disk.** ADK,
  Microsoft Agent Framework and Strands keep serving a skill they already loaded after
  `decimalai skills update` wrote a new version; the activation then names the old
  version, because that is what the model read. The version comes from the delivered
  copy's stamp, else the lock by the body's hash, else any version this process has
  seen. A body that is none of them is reported with its skill and hash and no
  version, and the platform resolves it if it can.
- **A skill loaded twice in one run is one activation.**
- **The router stays out of an agent whose own loader serves its skills** (ADK with a
  `SkillToolset`, CrewAI with `skills=`, an OpenAI `SandboxAgent` with `Skills`, Deep
  Agents, a Pydantic AI agent with the harness's `Skills`): no menu, no
  `load_skill` of DecimalAI's, so the model sees one catalog. Before, the OpenAI
  adapter renamed its own tool to `decimalai_load_skill` beside the sandbox's, and
  CrewAI warned that two catalogs reached the model.
- **Gap-fillers.** `decimalai.crewai.skill_tools()` gives CrewAI the resource reader and
  script runner it lacks (confined to installed skills; `scripts=False` leaves the
  runner out). `decimalai.agent_framework.skills()` adds the script runner Microsoft
  Agent Framework does not ship, and runs skill loads and reads without asking for
  approval (scripts still ask unless `auto_approve_scripts=True`).
  `sandbox_skills()` answers an unknown skill name instead of aborting the run, and
  warns when the sandbox would list no skills (it skips symlinked folders silently).
- Microsoft Agent Framework and Strands need no adapter: with `decimalai.init(otel=True)`
  their own OpenTelemetry spans become the trace, and the load is recorded on it.
- The Pydantic AI harness is graded at 0.57.0 (the `conformance-tests` floor), which keeps a
  user-only skill (`disable-model-invocation: true`) out of the model's catalog, as only
  Claude Code did before.

### Deprecated (unchanged, and kept one release longer)

The 0.14 disk verbs (`decimalai skills export <ref>`, `decimalai skills install <ref>`,
`SkillRouter.install()`, `install_skill()`, `pull_missing()`, `export_to_disk()` and the
`disk_export` writers) and the version 1 lock fallback still work in 0.16.0, with the same
warning. The 0.15.0 notes said they would stop working in 0.16; they now stop working in
0.17, and the warnings say so.

### Fixed

- `decimalai.flush()` now also exports the spans the `init(otel=True)` pipeline still
  holds. It drained only CrewAI's, so a short script could exit before a run traced
  through OpenTelemetry became a trace.
- The OpenTelemetry exporter joins each tool span's result onto the model's tool call
  (by `gen_ai.tool.call.id`), so a trace shows what a tool returned even when its
  input, cut at 200 characters, does not.

## [0.15.0] — 2026-10-15

### Added: registry skills on disk, managed like packages

A project lists the registry skills it wants in `.decimal/skills.toml`. Each one
is installed as a real folder, `.agents/skills/<install-name>/`, holding the
registry's own bytes, and `.decimal/skills.lock` (lock version 2) records every
file and hash it wrote. Commit the manifest and the lock; CI and Docker get the
same bytes back with `install --frozen`. `.agents/.claude-plugin/plugin.json`
makes `.agents` a Claude Code plugin named `decimalai-skills`.

- `decimalai skills add <ref>[@N|@latest]` resolves a registry name, url_slug,
  install name or skill id, records it in the manifest (`latest`, or pinned to
  version N), installs it and locks it. Adding it again with another version
  changes the version. `--no-install` only records it.
- `decimalai skills install` makes the folders match the manifest and the lock:
  new entries are installed, entries the manifest dropped are removed, and
  missing folders are fetched at their locked version. It never moves a version
  (that is `update`), and when every folder matches the lock it makes no
  network call.
- `decimalai skills install --frozen` is for CI and Docker. Nothing is
  resolved, and the manifest and the lock are never written; a missing folder
  is fetched by its exact lock entry and every byte is checked against it.
  `--offline` fails instead of fetching. The API key is sent only to the
  configured platform URL, never to a URL read from a committed lock.
- `decimalai skills update [<name>[@N|@latest]]` moves every `latest` entry to
  the newest version and leaves pinned entries alone. Each changed folder is
  replaced whole, so files a new version dropped disappear. If one skill cannot
  be updated, none is. `--dry-run` changes nothing; `--json` prints the plan.
- `decimalai skills remove <name>` deletes the folder and its manifest and lock
  entries. Nothing changes on the registry: Use links and forks stay.
- `decimalai skills status` shows each installed folder against the lock
  (clean, modified, missing, unmanaged), the manifest against the lock, an
  interrupted run, and a version 1 lock that needs `migrate`. `--remote` also
  asks the registry for newer versions, descriptions changed upstream and
  revoked versions. When `./skills` exists and a key is set, a second section
  compares the skills you wrote with the platform, as `status` did before.
  `--check` exits 1 on any drift, for CI.
- `decimalai skills verify [PATH] [--strict]` checks folders the way the native
  skill loaders read them, and writes nothing. In folders the lock lists every
  rule is an error. In other folders, and in `PATH`, the format rules every
  loader needs are errors and the SDK's own rules are warnings (`--strict`
  makes them errors).
- `decimalai skills migrate` converts a project with a version 1 lock (what
  0.14 and older wrote) or an npx lock: it writes the manifest and a version 2
  lock and installs every skill again from the registry. Old folders inside
  `.agents/skills` move to `.decimal/migrated-v1/`, old folders anywhere else
  stay and are listed, nothing is deleted, and a second run does nothing.
- A skill whose safety review is `caution` or `unreviewed` is asked about on a
  terminal and refused without one unless `--yes`. Blocked skills are always
  refused, and withheld ones unless your org owns or uses them. Skills your org
  owns skip the question.
- Without an API key, `add`, `install` and `update` work anonymously, for
  public skills only. A platform too old for these commands is refused with an
  error naming the missing route (exit 7); there is no silent fallback.
- The commands above take `--directory` (the project; by default the nearest
  folder with `.decimal/`, up to the repository root), and `status`, `verify`
  and `update` take `--json`. The exit codes are stable and listed in
  `decimalai skills --help`:

  | code | meaning |
  |---|---|
  | 0 | ok |
  | 1 | `status --check` or `verify` found problems; a journal conflict; another run holds the project |
  | 2 | usage error |
  | 3 | the lock or the manifest is missing or unreadable, or the lock is a version 1 or npx lock |
  | 4 | the lock is out of date with `.decimal/skills.toml` |
  | 5 | local edits, an unmanaged folder or a symlink block the operation (`--force` backs the folder up to `.decimal/backup/` and replaces it; symlinks are refused even then) |
  | 6 | integrity: served bytes differ from the declared or locked hashes, or `lock_hash` does not recompute |
  | 7 | unavailable: not found, ambiguous, withheld, blocked, version unsafe, no access, name taken, render gone or invalid |
  | 8 | network failure, or `--offline` needed a fetch |

- The same engine in Python: `from decimalai import skillpkg`, then
  `skillpkg.add()`, `install(frozen=True)`, `update()`, `remove()`, `status()`,
  `verify()` and `migrate()`. Each returns a `Result` of `changes`, `problems`
  and `exit_code`. Importing it loads no agent framework.
- **`decimalai.skills_dir()`** returns the project's managed root, absolute and
  symlink-resolved, for a framework's own skill loader;
  `skills_dir(relative_to=Path.cwd())` gives a relative path for loaders that
  want one. It raises when the project has no version 2 lock, naming
  `decimalai skills migrate` for a version 1 lock. The SDK's test suite runs
  eight native loaders on a project laid out as `install` writes it: Claude
  Code (through the Claude Agent SDK's `plugins=`), Google ADK's
  `SkillToolset`, the OpenAI Agents sandbox `Skills` capability, deepagents,
  Microsoft Agent Framework, Strands, pydantic-ai-harness and CrewAI. Claude
  Code also loads it with
  `claude --plugin-dir "$(git rev-parse --show-toplevel)/.agents"`.
- `log_skill_activation()` and `log_skill_loaded()` take `skill_id`,
  `version_id` and `body_sha256`, for a framework with no DecimalAI adapter
  that reads installed folders itself. Each installed `SKILL.md` carries them
  under `metadata` (`decimalai-skill-id`, `decimalai-version-id`,
  `decimalai-body-sha256`), and `discover_skills()` returns them on each
  descriptor.

### Changed: traces name the registry skill that ran

- A native loader reports an installed skill by its folder name, by its plugin
  name (`decimalai-skills:<install-name>`) or by its path, none of which the
  platform knows. Before a trace is sent, the SDK looks the name up in the
  project's version 2 lock and adds the registry name, skill id, version id and
  body hash. An entry that already carries ids, or whose hash names another
  body, is sent as reported. A folder edited locally is sent with the hash of
  the body on disk, `modified: true` and no version id, so the edit is not
  credited to the registry version. This covers the traces the SDK builds;
  `ingest_raw_trace()` sends its payload as given. A failed lookup never costs
  a trace.
- Installing a skill to disk no longer counts as serving it. `skills add`,
  `install`, `update`, `migrate`, `pull` and `SkillRouter.export()` fetch the
  registry's bundle, which the platform records as a fetch, separately, and
  the skill's served count does not move. In 0.14, `skills export` read the body through
  the delivery route and was counted as served; 0.14 clients still are.

### Breaking: no adapter writes skills to disk

- `instrument()` on LangChain and OpenAI Agents no longer copies platform skills
  into the working directory, and an existing `.agents/skills` folder no
  longer counts as permission to do so. Registry skills reach disk only when a
  `decimalai skills` command (or `skillpkg`) runs. If you asked for skills on
  disk (`disk_sync=True`, or `skill_authority="harness"`), a WARNING says so
  once per process and names `decimalai skills add` and `install`.
- `disk_sync` now only decides whether the adapter reads local SKILL.md files
  and uploads the ones you wrote. That upload, `decimalai skills sync`,
  `sync_to_platform()` and the authored section of `status` skip folders that
  carry the registry's stamp (`metadata.decimalai-skill-id`: installed, pulled
  or exported ones), so a registry skill is never copied into your org.

### Deprecated: the 0.14 disk verbs, which now run the package manager

The deprecated verbs below still work in 0.15, warn once per process and name
their replacement. Unless noted, each stops working in 0.16.

- `decimalai skills export <ref>` is `skills add <ref>`. `--agent` is ignored
  with a warning (there is one root), `--scope global` exits 2 and names
  `decimalai skills pull <ref> --out ~/.claude/skills`, and `--out` is taken as
  the project directory.
- `decimalai skills install <ref>` (with a reference) is `skills add <ref>` and
  **no longer forks** the skill into your workspace. For an editable copy use
  `router.fork()` or the dashboard. `install` with no reference is the new
  command above.
- `SkillRouter.install()` and `install_skill()` add the skill like `skills add`
  and **no longer fork**: the result's `fork` and `install` are None.
- `SkillRouter.pull_missing()` runs `skills install` when the project has
  `.decimal/skills.toml`. Without one it writes nothing and warns once with the
  command to run. It never copies every org skill to disk again.
- `SkillRouter.export_to_disk(skills=[...])` adds each named skill (deprecated,
  no removal version set). `export_to_disk()` with no `skills` adds every skill
  `list_skills()` returns, each listed in the manifest by name; that form stops
  working in 0.16.
- `disk_export.export_skill_to_disk()` and `export_skills_to_disk()` render
  SKILL.md locally in the registry's format and write folders no lock vouches
  for. They need the skill's registry ids: a 0.14-shaped `{name, description,
  body_markdown}` dict raises `ValueError`. They never create a lock, only keep
  an existing version 1 lock up to date, and never touch a version 2 lock.
- Not deprecated, but running the new engine: `SkillRouter.export(name)` is
  `skills add` (no fork, nothing read through the delivery route) and returns
  its old keys plus `lock_entry` and `result`; `SkillRouter.status()` reports
  the package manager's state for `project_root` and reaches the network only
  with `remote=True`; `SkillRouter.update_skills()` is `skills update`.
- **`update_skills(force=True)` means force.** A folder edited by hand stops
  the update (none is applied) unless `force=True`, which backs it up to
  `.decimal/backup/<txid>/` and replaces it. In 0.14 `force=True` re-wrote every
  skill whether or not it had changed upstream.
- Outside the version 1 fallback below, `agents=` on these methods is ignored
  with a one-time warning. `scope="global"` on `export()`, `install()`,
  `export_to_disk()` and `update_skills()` raises `ValueError` naming
  `decimalai skills pull <name> --out ~/.claude/skills`.
- In a project whose lock is still version 1, the old verbs keep working the
  0.14 way (folders where 0.14 put them, the version 1 lock updated) and warn
  once to run `decimalai skills migrate`. 0.16 removes this fallback.
- `decimalai skills status DIR` stays: it prints the authored section for DIR.

### Changed: `decimalai skills pull`

- It writes the registry's exact files to `<out>/<install-name>/`: SKILL.md
  with the registry's frontmatter and stamp, the bundled files, and
  `eval.yaml` when the skill has one. `--stdout` prints the served SKILL.md,
  frontmatter included. It is still a loose copy that nothing updates; `skills
  add` is the managed way.
- A folder that already holds different files is left alone with exit 5
  unless `--force`, which leaves files that are not part of the skill in
  place. 0.14 overwrote it silently. A folder inside a project's managed
  `.agents/skills` is refused with exit 5, with or without `--force`.
- Exit codes: 7 when the skill is not found, not public or withheld, 8 when
  the platform cannot be reached (after one retry on a timeout), 6 when a
  served file would land outside the folder or does not match its hash. 0.14
  exited 1 for every failure.

### Upgrading from 0.14

- A project with a `.decimal/skills.lock` that 0.14 or older wrote: run
  `decimalai skills migrate` once and commit `.decimal/skills.toml` and
  `.decimal/skills.lock`.
- **Do not run decimalai 0.14 or older in a project 0.15 manages** where it
  writes skills: `skills export`, `skills install <ref>`,
  `SkillRouter.export*()` / `install()` / `pull_missing()`, or an adapter with
  disk sync on (0.14's adapters write into `.agents/skills` when it exists).
  The old writer merges its own entries into `.decimal/skills.lock`;
  `install --frozen` then exits 3, `status` warns about the entries, and
  `skills install` drops them and leaves their folders unmanaged. Upgrade
  every checkout, CI image and agent host that touches the project together.

### Changed: reading SKILL.md and finding the project

- Frontmatter is read with PyYAML: quoted descriptions with escapes are
  decoded, list values are read and then joined into strings for callers, a
  value YAML would retype (`yes`, `404`, `1.10`, dates) keeps its written text,
  and invalid YAML falls back to the simple reader with a warning. A name may
  start with a digit (`2slides-ppt-generator` was skipped). Category, skill
  type, skill scope and invocation are read from `metadata` (`decimalai-*`
  keys) first, then the top level; `skills scan` reads the category the same
  way.
- Descriptors from `discover_skills()` carry `managed`, `registry_name`,
  `skill_id`, `version_id` and `body_sha256`. Discovery includes the managed
  root, searches the working directory before the project root (a monorepo
  package keeps its own skills), and lists a skill once.
- The project directory (for discovery, install identity and every
  `decimalai skills` command) is the nearest `.decimal/` with a manifest or
  lock, then any `.decimal/`, then the repository root. The search never goes
  above the repository, and never reaches the home directory from a folder
  under it, so run from such a folder outside a repository, the SDK no longer
  reads or uploads the personal skills in your home directory.
- `decimalai skills status` writes nothing. Without a sync baseline
  (`.decimal/install.json`, which `skills sync` creates) it asks the platform
  nothing and says to sync once; 0.14 created an install identity on the spot.
- `.decimal/.gitignore` is kept listing `install.json` and the engine's working
  files (`staging/`, `backup/`, `migrated-v1/`, the journal and the process
  lock); missing lines are appended and existing ones kept.
- `decimalai skills benchmark` sends a category only when it is text; a list
  made the platform refuse the request.

### Dependencies

- New core dependencies: `PyYAML>=6.0.2` (SKILL.md frontmatter) and `tomli>=2` on
  Python 3.10 (`.decimal/skills.toml`; 3.11+ uses `tomllib`).
- `skillevaluation>=0.8.0` (was `>=0.4.0`), for `skillevaluation.skillfmt`, the
  on-disk format module the registry renders with.

### Fixed

- **OpenAI Agents: a model turn that calls a tool records the call.** The
  `llm_call` of a turn whose output is a function call (a `load_skill` call, or
  any tool) carried `output: null`, no `tool_calls` and `finish_reason: "stop"`,
  so the trace hid what the model decided. Each call is now on `tool_calls`
  (tool name and argument dict) with `finish_reason: "tool_calls"`, and on
  `output.tool_calls` in the chat-completions shape with its call id. When the
  tool's span ends, the same entry gets its `status`, `result` and
  `latency_ms`, and takes the span's id, so a reader that joins tool calls with
  tool spans by id counts one call, not two. A handoff (`transfer_to_<agent>`)
  is closed by its handoff span the same way, with a result naming the target
  agent. A call never seen to run stays `running`. Both the Responses path and
  the chat-completions / LiteLLM path.
- **OpenAI Agents: tool span previews keep 2000 characters instead of 200**,
  which is what the platform stores, so a loaded skill body shows its first
  paragraphs.
- **Evals see the tool calls a trace recorded.** `trace_to_trace_data` read a
  tool call's name only from `name` or `function.name`, and its arguments only
  from a dict `function.arguments`. Every adapter records `ToolCallRecord`
  (`tool_name` + `args`), so each recorded call reached an eval as
  `ToolCallView(name="", args={})`. The reader now accepts `tool_name`, `name`
  and `function.name`, takes arguments from `args`, `arguments` or
  `function.arguments`, and parses a JSON-string `arguments` into a dict.
- **`decimalai init <agent>` no longer presents the attached skills as
  everything the agent uses.** The header listed `GET /agents/{name}/skills`
  as "Skills this agent will use", but an agent is also offered every skill its
  workspace owns unless that skill is set to "Only agents it's assigned to", so
  a skill created a moment ago was missing, and an agent with no attachments was
  told it would "run as a plain model call". The header now says "Skills
  attached to this agent" and states the workspace-wide offer, and the summary
  line counts "skills attached".

## [0.14.0] — 2026-10-14

### Breaking: every framework extra floors the framework's latest release

Older framework releases are no longer supported, and the code paths that
existed only for them are gone.

- New floors: langchain-core 1.6.10, langchain 1.4.5, langgraph 1.2.15,
  openai 3.30.0, openai-agents 0.23.1, pydantic-ai-slim 2.56.0, google-adk
  2.12.0, anthropic 1.13.0, claude-agent-sdk 0.2.166, llama-index-core 0.14.25,
  google-genai 2.30.1, litellm 1.105.0 (`[evals]`), crewai 1.15.27 (test
  extras). The `anthropic<1.0.0` and `langchain-core<2` caps are removed.
- `decimalai[pydantic-ai]` installs `pydantic-ai-slim[openai,google,anthropic]`
  instead of the `pydantic-ai` meta package, whose logfire extra cannot be
  installed beside google-adk.
- `[evals]` is no longer part of `[all]`: litellm pins `openai<3`, and
  `[openai]`, `[openai-agents]` and `[pydantic-ai]` need `openai>=3`.
- `[adk]`, `[pydantic-ai]` and `[all]` need Python 3.11+, because the google-adk
  and pydantic-ai-slim releases they floor require it. The core package and
  the other extras still install on Python 3.10.
- pip reports neither conflict. Asked for `[evals]` beside `[openai]`,
  `[openai-agents]`, `[pydantic-ai]` or `[all]`, or for `[adk]`,
  `[pydantic-ai]` or `[all]` on Python 3.10, it installs decimalai 0.13.9, the
  newest release whose requirements still resolve, and prints nothing (uv does
  the same). `pip show decimalai` says which release you got. A floor on
  decimalai itself, such as `pip install "decimalai[adk]>=0.14"`, makes pip
  fail with an error instead (on Python 3.10, "No matching distribution found
  for google-adk>=2.12.0"). `decimalai init --framework adk`
  or `--framework pydantic-ai`, run on Python 3.10, says so under the install
  line it prints.

### Breaking: the `init()` framework flags and `DECIMAL_AUTO_TRACE` deliver skills

- `init(langchain=True)`, `init(openai_agents=True)`, `init(adk=True)` and
  `init(crewai=True)` now turn the skill loader on, the same install as that
  adapter's `instrument(agent_name=..., enable_skill_loader=True)`. Through
  0.13.9 they installed tracing only, so the setup the docs teach traced well
  and delivered no skills. The provider flags (`openai=`, `anthropic=`,
  `google=`) stay tracing-only.
- `DECIMAL_AUTO_TRACE=langchain`, `openai-agents`, `adk` and `crewai` call those
  same flags at import, so a deployment set up with environment variables and
  no code starts delivering skills when it upgrades.
- With the loader on, those adapters send the turn's message (on CrewAI, the
  task description) to the platform's router before the model sees it, and add
  a skills menu to the prompt, plus a skill body on the adapters that inject
  one. The routing call has a 5 s read budget by default, and a repeat within
  30 s reuses the answer.
- Two opt-outs keep a flag to tracing only: `init(..., skills=False)` in code,
  and the new `DECIMALAI_SKILLS=0` environment variable, which is the default
  of `init(skills=...)` and the opt-out on the `DECIMAL_AUTO_TRACE` path, where
  there is no `init()` call to pass an argument to. `0`, `false`, `no` and
  `off` turn the loader off. A value the SDK does not recognise turns it off
  too, and logs a warning. An explicit `skills=` argument wins over the
  variable, and the variable does not change an explicit
  `instrument(enable_skill_loader=True)`.
- Re-running `init()` with a different API key, base URL, `inject_skill_body`
  or `load_skill_tool` drops every adapter's cached skill router. Before, a
  second `init(api_key=B)` sent traces as org B while routing org A's skills.

### Fixed: silent non-delivery and crashes

- Google ADK: `Runner(app=App(...))` and `InMemoryRunner(app=...)`, the shape
  `adk web` builds, no longer raise `ValueError` after `init(adk=True)` or
  `instrument()`. The DecimalAI plugin is added to a copy of the App, and an
  explicit `DecimalaiPlugin` under any name is no longer doubled by the global
  one.
- OpenAI Agents: `SandboxAgent` gets the skills menu and a working `load_skill`
  tool. When the sandbox's own Skills capability already registers
  `load_skill`, DecimalAI's tool is exposed as `decimalai_load_skill`.
  `instrument()` is safe to call more than once, including after
  `init(openai_agents=True)`: one trace processor, one trace per run.
  DecimalAI's `load_skill` result is never taken as the run's answer: an Agent
  with `tool_use_behavior="stop_on_first_tool"` used to end its run with a
  skill body, and a custom `ToolsToFinalOutputFunction` was handed DecimalAI's
  tool. Both now see only the agent's own tools.
- OpenAI Agents: an agent whose `instructions` is your own function (sync or
  async, on `Agent` or `SandboxAgent`) is routed. Your function runs as
  before, and the skills menu is appended to what it returns. Through 0.13.9
  such an agent got the `load_skill` tool but no menu and no routing
  decision, so its loads named none and the platform served any public skill
  by name. If your function already appends a fragment from your own
  `SkillRouter` (the 0.13.9 docs' workaround), remove that, or the menu
  appears twice.
- OpenAI Agents: runs with tracing disabled (`RunConfig(tracing_disabled=True)`,
  `set_tracing_disabled(True)` or `OPENAI_AGENTS_DISABLE_TRACING`) each get
  their own run scope. Before, every untraced run shared one (the Agents SDK
  gives them all the trace id `no-op`): one body budget between them, and each
  run's loads named whichever run had routed last. The adapter also kept a
  record of those runs that nothing read or released.
- Pydantic AI: the skills menu is an instructions function routed once per run,
  so every turn of a conversation (`message_history=`) is routed and traced,
  not only the first. A second tool named `load_skill` no longer makes every
  run raise `UserError`; DecimalAI's tool is exposed as `decimalai_load_skill`
  then. Routing uses the agent name the trace is filed under, not the variable
  name Pydantic AI infers for an unnamed `Agent`. `load_skill` sends that same
  agent name, so the body is the agent's pinned version, and a skill assigned
  to the agent loads even when the public registry hides it.
- Anthropic: `messages.stream()` and `messages.parse()` (sync and async) get
  skills, not only `messages.create()`. A run named with
  `decimalai.providers.agent_run(name)` is routed for that agent, the one its
  trace is filed under; it used to route as `instrument(agent_name=...)`, or as
  no agent, so the agent's assignments and pins were ignored.
- Google ADK: `Runner(agent=...)`, `Runner(node=...)` and
  `InMemoryRunner(agent=...)` no longer raise ADK's `plugins` DeprecationWarning
  after `init(adk=True)` when you passed no plugins. The DecimalAI plugin goes
  in through the `App` ADK wraps the agent in, so a suite run with
  `-W error::DeprecationWarning` can build a runner again.
- Google ADK: tool results reach the trace. Every ADK tool call used to be
  recorded as `success` with no result: the record built from the model turn
  never got one, and the tool callback's record, which had it, was dropped
  because a record of that name already existed. The result now lands on the
  matching record, found by the function-call id ADK assigns, so parallel
  calls to one tool each get their own. It is stored as bounded JSON (as text
  when it has no JSON form), and a tool that raises marks its own record.
  Results of ADK's own `SkillToolset` (`load_skill`, skill resources and
  scripts) keep the skill's name and frontmatter metadata whole. Those native
  loads are not yet counted as skill activations.
- `init(enabled=False)` also stops a skill loader an earlier `init()`
  installed: no message is routed and no skill is injected or loaded while the
  SDK is disabled. Before, traces stopped but every user message still went to
  the platform. `init(enabled=True)` turns it back on.
- LangChain: skills are routed for the agent the run's trace is filed under (a
  per-call `CallbackHandler(agent_name=...)` or a named graph), not only for
  `instrument(agent_name=...)`. Unnamed runs used to route as no agent, so
  agent assignments and version pins were ignored.
- LangChain on Python 3.10: an async `create_agent` run (`ainvoke` /
  `astream`) now logs a warning the first time its model call arrives without
  the run. asyncio on 3.10 cannot hand a run's config to an async LangGraph
  node, and `create_agent`'s model node calls the model without passing it on,
  so those calls route without the agent the trace is filed under (that
  agent's skills and pins are not offered) and are missing from the trace.
  This was silent, and is unchanged otherwise: it is LangChain's limit, and
  0.13.9 behaves the same. It corrects the 0.11.0 note below, which says
  per-run attribution holds on 3.10 with `langchain-core>=1.4.8`; that holds
  for runnables that pass their config on, not for this node. Sync `.invoke()`
  runs, nodes that pass `config` to the model, and Python 3.11+ are
  unaffected.
- The blocking routing call no longer runs on the event loop in the async
  paths of the LangChain, OpenAI Agents, Pydantic AI and ADK adapters, nor in
  `AsyncAnthropic`'s `messages.create()`, `messages.stream()` and
  `messages.parse()`. CrewAI hooks are synchronous by CrewAI's design; the
  adapter warns once when CrewAI runs one on a running loop (only the
  deprecated `CrewAgentExecutor` under `Crew.akickoff()` does).
- `AsyncAnthropic().messages.stream()` routes when its `async with` block is
  entered, not when it is called. It returns a manager with the same
  `async with` interface, which yields the SDK's own `AsyncMessageStream`, but
  is not an `AsyncMessageStreamManager` instance.
- Google ADK: model turns of one invocation that ask the same question at the
  same moment (a `ParallelAgent`'s branches) share one routing call, so a user
  turn is still one routing decision, and it is the one the trace names.
- CrewAI warns once when `Agent(skills=...)` / `Crew(skills=...)` puts CrewAI's
  own skill catalog in the same model call as DecimalAI's menu.

### Changed: skill routing

- A skill body is injected only when the platform says it ranked the result
  by this turn's message (`query_ranked`). A degraded result still injects
  when it is ranked: lexical-only retrieval during an embedding outage, or a
  fallback menu whose top row matched the message. The top row of a menu that
  nothing in the message matched no longer lands in turns like "thanks!".
  From a platform that does not send `query_ranked`, a `full_menu` result
  counts as unranked and retrieval as ranked. Two bodies are injected ranked
  or not, because there is no wrong one to pick: the `priority_skills` the
  platform offered, and the agent's only skill (a show-all menu whose
  `rows_total` is 1), so a reworded question in a one-skill workspace still
  gets the body on the adapters with no `load_skill` tool. That skill's body
  also reaches small talk.
- `load_skill` names the run's routing decision (`routing_id`) on each body
  request, and the platform decides what to serve. Skills the org owns, has
  installed or has assigned to the agent load whatever the menu showed,
  including one the menu cap left off this turn's menu. A skill reachable only
  through the public registry loads just when the run was offered it, so a
  prompt injection cannot load an arbitrary registry skill by name. The SDK
  refuses no name itself: a load from a router that has never routed (a
  hand-built menu, a direct `SkillRouter.load_skill()` call) names no decision
  and is not confined, and neither is a load against a platform that does not
  yet read `routing_id` on `GET /skills/{name}/body`.
- The in-turn `/body` fetch uses the 5 s hot-path budget and the circuit
  breaker, like `/route` and `/menu`. Disk export keeps the cold budget.
- `routing_status()` turns unhealthy on 401, 402, 403, 429 and 5xx responses
  (new `http_errors` and `last_status_code` fields), not only on timeouts. A
  404 for an unknown skill name is not a failure. It reports the failures of
  every API key and base URL the process routes with; one the process stopped
  using stops counting 60 s after its last call, once another is in use.
- The routing circuit breaker is per base URL and API key for failed
  responses (401, 402, 403, 429, 5xx), and per host for transport failures
  (timeouts, refused connections). One key's revoked credential, plan limit or
  rate limit no longer pauses routing for the other keys in the process, and
  the ERROR line names the likely cause instead of always suggesting a longer
  timeout.
- A slow failed routing call (a timeout, or any failure that took a second or
  more, such as a 429 whose `Retry-After` waits ran out) is cached for the
  turn, so the other model calls of that turn do not each wait it out again.
  For a caller that passes no `scope=` (LangChain, a hand-written loop) it is
  held 5 s, not the 30 s a success is kept, so one timeout no longer strips
  skills from other conversations sending the same message. A fast failure
  (an edge 429, a 5xx, a 401) is not cached: the next call retries, and three
  in a row open the breaker. An open breaker is not cached.
- `load_skill` tells the model when the platform was unavailable instead of
  saying the skill does not exist.
- Routing no longer asks the platform for skill attachments it discarded.
- Skill names with `#` or `?` are percent-encoded in `/body` requests.

### Added

- `decimalai agents create NAME` creates an agent from a terminal, the same
  call as the dashboard's create form. `--pack ROLE` starts it on the pack's
  starter prompt and starter skills (`--no-starters` keeps only the prompt);
  `--skill` attaches your own or public registry skills by name, slug or id,
  repeatable; `--prompt-file` sets the system prompt. Skill names resolve
  exactly. An unknown one stops the command before anything is created, and a
  skill the server refuses (such as a plan limit) is named in the output. The
  same call is available as `DecimalAIClient.create_agent()`. `decimalai init`
  now points at it when the agent doesn't exist yet.

### Conformance suite

- Three contract items, each red for at least one framework before this
  release's fixes: C17 (a tool call recorded as done carries what the tool
  returned), C18 (the agent a run is routed for is the agent its trace is
  filed under, including an agent the framework does not name) and C19 (every
  turn of a conversation is routed, on that turn's own message).
- An entry-shape axis (S1) grades the second documented ways into a
  framework: ADK `Runner(app=App(...))`, OpenAI `SandboxAgent`,
  `init(openai_agents=True)` followed by `instrument()`, and Anthropic
  `messages.stream()`. Each was red before this release's fixes.
- The matrix runs in two environments, `DECIMAL_TEST_ENV=openai3` and
  `openai2`, because no single environment can hold openai-agents beside
  crewai and litellm. A driver whose framework is installed below the SDK's
  floor reports NOT RUN instead of grading a release the SDK no longer
  supports.
- The probe answers routing in the platform's own shapes (`strategy`,
  `query_ranked`, the split between the stable menu and the per-turn tail),
  and the CrewAI driver sets the telemetry variables CrewAI reads.

## [0.13.9] — 2026-10-10

- OpenAI Agents native skill loaders now honor the executing agent's saved installation scope and version pin, including prebuilt agents, clones and handoffs. Custom user loaders remain unchanged.
- Parallel skill loads retain every delivered immutable version witness on the shared run, so the trace records the bodies that actually ran.
- Full skill menus preserve the executing agent's scope.

- ADK synchronous `Runner.run()` preserves the enclosing DecimalAI trace as
  its parent across ADK's worker thread. The handoff belongs to each invocation,
  including reused and concurrent runners; explicit plugin parents still win
  and standalone invocations remain roots.
- Skill delivery keeps complete immutable bodies or omits them when they do
  not fit. The default per-body character cap now follows the existing
  6,000-token body budget (24,000 characters with the same estimate); explicit
  caller caps still apply. Prompt injection and `load_skill` reject partial
  server responses and enforce the total budget on the first body too. A
  refused body emits no delivery or load witness. Previously bodies above
  8,192 characters were clipped while retaining their full version's hash,
  preventing the recorded prompt from proving which complete version ran.
- CrewAI gets automatic skill delivery (crewai>=1.15.3).
  `from decimalai.crewai import instrument;
  instrument(agent_name="support", enable_skill_loader=True)` routes every agent
  turn through `SkillRouter` and inserts the menu and skill bodies after CrewAI's
  own system prompt, using CrewAI's public `before_llm_call` hook. Same telemetry
  as the LangChain and ADK loaders: the trace carries the `routing_id`, the
  skills offered in the prompt and the skills whose body was delivered, and
  nothing is recorded as activated (there is no `load_skill` tool on this rail).
  Routing uses the task description, so CrewAI's own wrapper text and reflection
  prompts don't skew it; a task's later model calls replace the block instead of
  stacking it. `instrument()` also turns on CrewAI tracing — the exporter
  `init(crewai=True)` installs — once per process, so `init(crewai=True)`
  followed by `instrument(enable_skill_loader=True)` adds only the loader. Calls
  CrewAI makes outside an agent executor (output conversion, guardrails,
  planning) are left alone. `decimalai init --framework crewai` now says there
  is no template yet instead of "no prompt seam".
- `decimalai.crewai.instrument(on_trace=fn)` hands you each CrewAI run's trace,
  on the contract the LangChain and ADK observers already keep: `fn` is called
  once per run, failed runs included, with a detached copy of the finished
  `RunTrace` (its `id`, `parent_trace_id`, routing id, delivered skills and
  model calls), before export. An observer that raises is logged; the run and
  its trace carry on. Each `instrument()` call sets the observer for runs that
  start afterwards. Before this, nothing a caller held could name the CrewAI
  trace, which is assembled from OpenTelemetry spans under an id minted at
  export.
- A CrewAI run made inside `decimalai.start_trace()` is now filed as that
  trace's child (`parent_trace_id`), captured when the run starts, the way
  LangChain and ADK runs are. This applies to `init(crewai=True)` as well. The
  skill router also stamps a delivery onto the enclosing trace, and the
  platform credits the use once only when the run's trace is that trace's
  linked child (and the enclosing trace made no model call of its own), so a
  CrewAI run wrapped in `start_trace()` was credited twice.
- `decimalai.flush()` first exports CrewAI runs still queued in the
  OpenTelemetry batch processor, waiting at most five seconds, and only then
  drains the sender. A short-lived process can now report on a CrewAI trace
  that exists. The SIGTERM handler does the same. Processes that never set up
  CrewAI tracing are unaffected.
- The `conformance-tests` extra's CrewAI floor moves from 1.6.1 to 1.15.3, the
  lowest version that passes the CrewAI conformance column. 1.6.1 could not be
  traced (the OpenInference instrumentor needs crewai>=1.10.1), crewai
  1.7–1.14.6 cannot be installed beside decimalai (they pin `click<8.2`), and
  1.14.7 and 1.15.0–1.15.2 lose the model's reply text from the trace.
- Long-running processes no longer start logging "skill rail overflow" after
  about 4,096 runs. The ADK, Anthropic, OpenAI Agents and Pydantic AI skill
  loaders each left a per-run entry on the skill router that nothing removed:
  from run 4,097 on, every new run evicted an older entry and warned, and a
  LangChain run in flight in the same process could lose its routing decision.
  Every loader now releases its entry as soon as the routing call returns, and
  the OpenAI Agents `load_skill` tool does the same for each skill it loads.
- `DECIMAL_AUTO_TRACE=crewai` now traces CrewAI. It used to install only the
  generic OpenTelemetry exporter, which CrewAI never sends spans to, so it
  captured nothing; it now does what `init(crewai=True)` does.
- `init(crewai=True)` no longer reports "tracing enabled" when the OpenInference
  CrewAI instrumentor refuses the installed CrewAI (it instruments only
  crewai>=1.10.1). It warns that no CrewAI traces will be captured and names the
  version conflict. The same applies to the provider instrumentors that
  `init(crewai=True)` and `init(openai=True)` / `anthropic=` / `google=` turn
  on: a refused instrumentor is no longer reported as enabled or recorded as
  instrumented.
- Test extras: `crewai-tests` floors crewai at 1.15.3 (was 1.14.6, which cannot
  be installed beside decimalai), and `providers-tests` floors
  `openinference-instrumentation-openai` at 0.1.45 (was 0.1.18). Every release
  up to 0.1.44 fails to instrument under wrapt 2.x, which every fresh install now
  gets, so no OpenAI call was traced.

## [0.13.8] — 2026-10-06

- `decimalai starter support --project ./support-agent` downloads a frozen,
  runnable Support project without a DecimalAI account. The standard-library
  runtime uses your OpenAI key locally and uploads no traces;
  `python3 agent.py --check-setup` verifies files and `--checks` makes two task
  and two judge calls. When a selected skill can't be bundled, the error names
  it and prints the command that builds the project without it. Uses the
  platform's public starter endpoint (live since 2026-10-06).
- Platform requests retry within a 30-second total budget and never before a
  server-directed `Retry-After`. Project checks name DecimalAI quota, rate-limit,
  credential and backend errors separately from provider quota and provider
  429s, so the suggested next step matches the cause.
- Generated Support project READMEs explain returning customer work and the
  public usage contract, including fleet activity, publication timing and
  incomplete historical coverage.

## [0.13.7] — 2026-09-24

- Generated Pydantic AI agents recover from temporary 429/503 provider failures
  inside the model request, preserving completed tool results. Each request has
  up to three attempts within 30 seconds; the generated turn has a 90-second limit.
- The opt-in `decimalai.pydantic_ai.retry_model_requests` helper distinguishes
  depleted billing from throttling, respects Retry-After, and propagates terminal
  failures and cancellation. Provider SDK retries share the same time budget.
  Streaming requests are passed through unchanged.
- Request outcomes and attempt counts now survive OpenTelemetry export into
  DecimalAI span attributes, including failed attempts that later recover.

## [0.13.6] — 2026-09-23

### Fixed
- The Support sample judge could reject a correct conditional billing-review path,
  although that path is explicitly in the supplied ticket facts. Clarify the same
  rubric and calibrate against the exact production reply that was falsely rejected.
  Promises to perform reviews or account actions remain failures.
- Failed behavior checks now print each failed criterion and its reason beside the
  case result, so users can diagnose a failed check without opening the JSON receipt.

## [0.13.5] — 2026-09-23

### Added
- `decimalai init <agent> --project <new-directory>` generates a runnable LangChain
  Support draft agent, two sample behavior checks, dependency pins and a deployment
  handoff README. The generated agent and checks use the same prompt and selected
  skill bodies. Requires the Support starters and a platform with setup checks enabled.
- `python check_agent.py` records each attempt separately and confirms its exact
  stored traces and delivered configuration. `--resume` retries delayed trace
  confirmation without another model call; edited configuration makes evidence stale.
- Optional LangChain `instrument(runtime_policy=...)` appends application constraints
  after skill bodies. Generated draft agents use it with a bounded reply guard to
  reject unsupported action promises. This is a narrow draft guard, not a general
  safety guarantee or permission to take customer actions.

### Fixed
- LlamaIndex 0.14.25 starts streamed synthesis after `query()` returns. Lazy model
  spans now stay in the original query's trace while each stream chunk is consumed,
  retaining token counts and answer text without mixing interleaved requests.

### Scope
- The new project defaults to `gpt-5.4-2026-03-05` and two clearly marked sample
  support tickets. Passing these checks does not certify broader behavior, skill
  lift, hosted deployment, or a five-minute onboarding claim. Existing single-file
  scaffolds and other framework defaults are unchanged.

## [0.13.4] — 2026-09-13

### Added
- **`skills sync` carries the bundle.** Text files one level under `references/`, `scripts/`,
  `templates/` and `assets/` beside a `SKILL.md` are sent as the sync item's `attachments`
  and mirrored onto the new version (server caps: 50 files, 500 KB each, text only). Until
  now the CLI synced `SKILL.md` and `eval.yaml` and silently left the bundle behind, while
  `skills pull` delivered bundles an author had never been able to push. Programmatic
  `sync_to_platform` does the same. (CUJ 27)

## [0.13.3] — 2026-09-08

### Fixed
- **A LangChain run inside a generic trace is now its child, not an unrelated root.** An app
  can wear both tracers at once — `@decimalai.trace` / `start_trace()` around the call and the
  LangChain adapter installed process-wide by `instrument()`, the composition the README
  documents — but no adapter consulted the generic context, so one logical run shipped as TWO
  root traces. The generic envelope only collects what `log_llm_call` puts in it, so with the
  model calls going through LangChain it arrived with zero `llm_calls` and zero spans. Measured
  on DecimalAI's own fleet (2026-09-07): 3,604 such traces in 3 days, 31.9% of the langchain
  path against 0.00% on every other framework, each an empty envelope beside a full sibling.
  Downstream, an empty envelope reads as having used no components and is graded `keep` at
  score 1.0 against every manifest (100% keep, versus 80.1% for real traces), so those runs
  could never be flagged for replay. The adapter now captures the live generic trace id when a
  root run OPENS and sends it as `parent_trace_id`; the platform already walks children when
  grading, so the envelope's grade becomes evidence-based with no server change. An explicit
  sub-agent `parent_trace_id` still wins — the enclosing trace is a fallback, never an
  override — and the probe is fail-open (a raise while labelling a trace is worse than an
  unlabelled trace).
  **Known limit:** the generic context is a `ContextVar`, and LangChain copies the context for
  parallel work, so a run started through `.batch()`, `RunnableParallel` or an executor thread
  cannot see the enclosing trace. Absent means "unlinked, exactly as before" — never a wrong
  parent.
- **`decimalai traces import <file>.jsonl` answered 422 on every call.** `POST /api/v1/traces/import`
  takes multipart form-data (`file` + `agent_name`), and the CLI posted the raw bytes as
  `application/x-ndjson` — the command the endpoint's own docs sample prints, and the one the
  LangSmith/Braintrust migration guide gives, ended in an httpx traceback for everyone who ran
  it. It now uploads as multipart through a client that drops the SDK's pinned
  `Content-Type: application/json` (otherwise httpx's boundary never reaches the server),
  posts to the canonical `/api/v1/traces/import` / `/api/v1/traces/import-bulk` paths instead
  of the deprecated `/api/v1/import/*` aliases, gains `--agent-name` (required for JSONL unless
  every row carries `agent_name`), and prints the server's `detail` on a 4xx/5xx instead of a
  bare status code.
- **`decimalai skills sync` could overwrite uncommitted edits with the remote copy.** The local
  timestamp preferred git's commit time over the file mtime, which for a SKILL.md with
  uncommitted edits reports the author's newest work as the oldest state on disk. `newer_wins`
  then answered "remote wins" and — `--apply-pulls` defaults on — wrote the older body back over
  the edit with `↓ <name> → SKILL.md (v1)` as the only notice. The commit time is now used only
  while the file is clean; a dirty or untracked file reports its mtime. A fresh clone is still
  clean, so the checkout protection this existed for is untouched.
- **`decimalai skills sync` counted a frontmatter-only edit as nothing.** The backend reports
  `reconciled_metadata` for a body whose hash matched but whose frontmatter diverged — a real
  write that mints no new version. The summary knew five actions and not that one, so an author
  who edited a description saw every counter read zero. It now prints a `metadata` count and
  `~ <name> (metadata only — no new version)` per skill. Filing it under `no_change` would have
  said the edit did nothing.
- **`decimalai skills benchmark` crashed before printing the report URL on a run with no
  measured lift.** The backend always emits `pass_rate` and nulls its members when nothing was
  measured (every case's LLM call refused, or every expectation calibration-gated — the normal
  first-draft `eval.yaml` outcome), so `delta_pts >= 0` raised `TypeError`. Null members now
  render as `—`, and a run whose verdict is `error` wears `✗`, not the `✓` a passing run gets.

### Added
- `update_skill(offer_scope=...)`: set who the trigger router offers a skill to. `"workspace"` (the default) is every agent in the org; `"restricted"` is only the agents it has been assigned to. Until now a skill could not be taken off the ambient menu at all, so assigning it to one agent never stopped the router considering it for the others. Metadata only — it does not mint a new version.

### Docs
- README: the built-in deterministic scores (`completion`, `has_output`, `tool_compliance`,
  `latency`, `token_efficiency`) are attached by the **LangChain adapter only** — the kill
  switch is `instrument(..., builtin_evals=False)`, not `install(...)`; `inject_skill_body` is
  documented as tri-state (defaults on for `langchain` / `anthropic` / `adk`, off for
  `openai_agents` / `pydantic_ai`), and the delivery and framework tables gain their `adk` and
  Pydantic AI rows.
- RELEASING.md no longer says releases carry no attestation: every release since 0.10.3 is
  uploaded by `publish.yml` over Trusted Publishing and carries provenance.

### Internal
- The pre-commit ruff hook (`scripts/install-git-hooks.sh`) lints the **staged** files under
  `decimalai/` rather than the whole tree, so one session's half-finished edit no longer blocks
  another session's commit in a shared worktree. Its flags are literal and pinned against
  `ci.yml`'s Lint job by `tests/test_local_lint_hook.py`.
- The `openai_agents` conformance driver's comment stops claiming that seeding the registry
  grades the fabricated-activation mutation; what grades it is
  `tests/test_inference_never_writes_the_activation_rung.py`.

## [0.13.2] — 2026-09-05

### Added
- `smart_route()` now names WHY it returned an empty menu: `degraded_reason` is `http_<status>` / `timeout` / `circuit_open` / `transport`, so a caller can tell a Cloud Run edge abort (a 0 s 429) from a slow read or an open breaker instead of filing every empty menu as "no skill offered".

- **`decimalai init --framework adk`** writes a runnable Google ADK agent:
  Gemini by default (`gemini-3.5-flash`; a non-Gemini `--model` is refused up
  front, because `decimalai[adk]` installs no other provider), a `GOOGLE_API_KEY`
  guard on line one, and skills delivered by prompt injection through
  `instrument(agent_name=..., enable_skill_loader=True)`. The template was
  withheld on the premise that the hermetic J1 journey could not stand in for
  Gemini; that premise was false — google-genai honours `GOOGLE_GEMINI_BASE_URL`
  (since v1.72, google-adk 2.0.0's own floor), so the journey stub now speaks
  `:generateContent` and grades the ADK cell like the other three. Nothing in
  the generated file knows about the stub.
- **Every generated file refuses to run without the provider key its `MODEL`
  needs**, naming the variable and the `Set:` block `decimalai init` printed.
  Before, a missing `OPENAI_API_KEY` was a traceback from inside the provider
  client — after `init()`, `instrument()` and `load_agent()` had already made
  their network calls (on `openai-agents`, only at the first `Runner.run_sync`).
  The guard is derived from the same tables as the `Set:` block and is omitted
  where those tables only guess (a local provider, Pydantic AI's `test` model, an
  unknown prefix such as `azure_openai:`), so it never refuses a correct setup.
- The `langchain` template says at the call site that `create_agent` runs with
  `recursion_limit=9_999` (not langchain-core's 25) and how to cap it once a tool
  is added — as visible as `MAX_TURNS` / `MAX_REQUESTS` on the other templates.
- The conformance probe serves a `content_hash` with every skill body, the way
  the platform does, and C13b now requires a model-pulled activation to carry
  that hash. Before, no conformance run ever saw a `skill_hash`, and the one
  fidelity clause that existed skipped a null silently — an adapter that stopped
  stamping versions would have stayed green.

### Fixed
- A refused manifest registration no longer costs the trace. The caller-thread registration
  ladder is milliseconds by necessity, which cannot outlast a Cloud Run revision with no
  available instance; the trace was then shipped carrying a LOCAL id the platform had never
  stored and rejected with `400 manifest_id '...' does not exist`. Production took 1,315 of
  exactly those in the 48 h to 2026-09-04, all from this SDK. Re-registration now happens on
  the background sender, where waiting costs the caller nothing: five jittered attempts,
  bounded, and the trace is held until an id exists rather than sent under one that does not.
  Applies to every adapter that registers a manifest — langchain, the generic
  `@decimalai.trace` path, ADK, LlamaIndex, OpenAI Agents and the Claude Agent SDK. The
  last four had the same defect with no retry ladder at all, in two shapes: two stamped
  the local id and took `400 manifest_id ... does not exist`, two sent no id and took
  `400 manifest_id is required`. Both lose the trace.
- `_poll_for_trace` in the framework end-to-end tests raises `TraceNeverArrived` instead of a
  bare `AssertionError` whose message contained "Timed out" — the substring the live-test
  helper matches to classify a failure as provider-unavailable and SKIP it. A lost trace was
  being reported as a quota skip, the same defect class as the 2026-09-03 journeys finding.

- **`decimalai init` gave up on the first admission abort.** A single-instance
  backend at its concurrency limit answers HTTP 429 in ~0 ms with no Retry-After
  (Cloud Run's "no available instance"); measured on production 2026-09-03 that
  was 84-92% of requests in a ten-minute window. `init` made one
  `/api/v1/auth/verify` call — and `decimalai init <agent>` one bare
  `GET /api/v1/agents` and one `GET /api/v1/agents/{name}/skills` — and exited on
  any non-2xx, so the quickstart failed outright, and the scaffold wrote no
  `agent.py`, for anyone who ran it while the platform was busy (the fleet's
  scaffold canary filed those as `decimalai_init_wrote_no_agent_file`). All three
  calls now retry a 429/502/503/504 twice (0.5 s, then 1.5 s; a short
  `Retry-After` wins) before reporting the status. A 401/403 is a real answer and
  is never retried. The prompt read was already on the SDK's retry ladder and
  still only costs a note in the file, never the file.
- **The `openai-agents` scaffold died with a traceback when the model called a
  tool the file does not define.** The Support pack's starter prompt named
  `kb_search`; a model that called it raised
  `agents.exceptions.ModelBehaviorError: Tool kb_search not found` out of
  `Runner.run_sync` (the fleet's scaffold canary, 2026-09-04). `run()` now catches
  `ModelBehaviorError` the way it already caught `MaxTurnsExceeded` and returns a
  message naming the mismatch between the prompt's Tools line and the tools
  attached to the Agent. The hermetic J1 journey now replays that class: a second
  run of the generated file against a stub that calls an unknown tool must exit 0
  without a traceback.

## [0.13.1] — 2026-09-03

### Fixed

- **The LangChain adapter turned one refused manifest registration into a
  process-long outage for that agent.** `_register_snapshot` made a single
  `POST /api/v1/manifests` attempt and, on any failure, cached the snapshot's
  LOCAL id together with its hash — the exact pair its own dedupe check reads
  as "already registered". Every later trace from that agent then cited an id
  the platform had never stored, and ingest answered
  `manifest_id '…' does not exist` until the process restarted. Measured on
  production 2026-09-03, with the backend refusing requests at admission: 9% of
  all trace POSTs were that 400.

  The adapter now retries a refused registration on the same short ladder the
  generic adapter uses (three attempts, 0.6s in total, none for a 401/403), and
  a registration that still fails is recorded as UNREGISTERED: the trace about
  to ship still carries the local id and `routing_status()`'s sibling
  `export_status().last_manifest_error` names the cause, but the next trace
  from that agent re-attempts the registration instead of inheriting the
  failure. An empty run no longer adopts a failed registration's local id as
  the agent's manifest either.

- **A sub-agent's trace was built and never sent.** `on_chain_end` closed a run
  only when `parent_run_id is None`. That is the outermost callback of a
  top-level `chain.invoke()`, and it is the right boundary for that case — but
  it is not the only way a run finishes. The documented multi-agent pattern
  gives a nested `.invoke()` its own `CallbackHandler`, and that inner invoke
  runs inside the outer run tree: LangChain hands the sub-agent's handler
  exactly ONE chain end, carrying `run_id == parent_run_id == root`, and never
  one with a null parent. So every sub-agent trace, on every multi-agent run,
  was assembled and dropped. Runs are now closed on an open-chain balance —
  chain starts minus chain ends on that run — which reaches zero exactly when
  the run is done and cannot be tripped early by langchain-core 1.5.x reusing
  the root run_id for child steps.
- **The ADK adapter left the entire system prompt out of its traces.** It built
  `rendered_input` from `llm_request.contents` — the conversation turns — while
  ADK keeps the agent's instruction, and every routed skill body the adapter
  appends, in `config.system_instruction`. A separate field, and one nothing
  recorded. The adapter could route a skill, append its BODY, verify the append
  survived, and emit a trace with no skill text anywhere in it: delivery that
  was real and unwitnessable, which is the one state indistinguishable from
  never delivering at all. Every downstream signal reads that field — the SDK's
  own prompt-rung inference, the platform's activation detection, and the
  conformance contract's delivery items.

### Added

- **`decimalai.adk.instrument()` and `DecimalaiPlugin` accept
  `enable_load_skill_tool`.** Accepted and DORMANT, as on the LangChain
  adapter: ADK registers no `load_skill` tool, so the model cannot ask for a
  body and the strongest rung this rail reaches is DELIVERED. Passing True logs
  a warning naming the adapters that do have a tool loop and stays on prompt
  injection. Accepted rather than rejected on purpose — a flag silently dropped
  is how an adapter ends up credited with a channel it does not have.

## [0.13.0] — 2026-09-03

### Fixed

- **The hot-path routing budget was below what the platform can serve, so agents
  silently ran without skills.** 0.12.0 capped `/skills/route` and `/skills/menu`
  at a 2-second read. Measured against production: healthy, that endpoint serves
  p95 1.39s — so 2s left 1.4x of headroom, inside ordinary variance — and
  degraded it serves 8-30s. Our own automated test agents, which drive this SDK,
  went from delivering a skill body in 69.4% of sessions to 3.1% in the hour
  they restarted onto 0.12.0, with `no_skill_offered` going 7.9% to 77.6%.

  The failure is silent by design and that is the sharp edge: a hot-path timeout
  does not raise. `smart_route` returns an empty menu, the agent answers without
  skills, and the request succeeds. No exception, no 5xx — answers just quietly
  get worse. That state ran for 21 hours across all of them with every other health
  signal green.

  The budget is now **5 seconds** (3.6x the healthy p95, still a small share of an
  agent turn), overridable with `DECIMALAI_SKILL_ROUTE_TIMEOUT_S`, clamped to
  [0.5, 30], and read per call rather than frozen at import.

- **The circuit breaker turned a slow minute into a silent one.** Its cooldown was
  a flat 30s, so three slow calls bought a guaranteed half-minute of skill-less
  answers on a platform whose latency is bursty. It now starts at 5s and doubles
  per consecutive open to a 30s ceiling; one success resets the ladder. Opening
  logs at ERROR, not WARNING — while it is open, every agent in the process is
  answering without its skills.

- **`ManifestTracker` re-registered manifests this process had already
  registered.** It kept a single hash slot, so a snapshot that oscillates
  (A -> B -> A) sent three requests for two manifests. It now remembers every hash
  it has registered, in a bounded LRU. A genuinely new hash still registers —
  an agent that discovers a tool mid-run has a different manifest and the platform
  must be told.

### Added

- **`decimalai.routing_status()`** — the companion to `export_status()`, and the
  answer to a question a 200 cannot give you: are my agents actually getting their
  skills right now?

  ```python
  st = decimalai.routing_status()
  if not st.healthy:
      alert_oncall(f"agents running without skills: {st.last_error!r}")
  ```

  Reports `healthy`, `breaker_open`, `consecutive_failures`, `timeouts`, `opens`,
  `suppressed`, `read_budget_s`, `last_error`, `last_error_at`,
  `last_success_at`. Counters are cumulative for the process — a health check
  wants "has this ever degraded", not a gauge a recovery quietly resets.

## [0.12.0] — 2026-08-30

### Fixed

- **`decimalai init` produced an agent that could not read any of its skills.**
  On `langchain` — the framework you get by default — `inject_skill_body`
  defaulted to `False` and the adapter registers no `load_skill` tool, so both
  body channels were off. The model received a menu of skill *titles* with no
  mechanism to read them: asked a question only a skill body could answer, it
  invented a confident 15% where the body said 23.5%. `inject_skill_body` is now
  tri-state and resolved per adapter — no tool loop means inject, because it is
  the only channel; a tool loop means don't double-deliver; an explicit setting
  always wins. `openai_agents` infers this from the registration *outcome*
  rather than the config flag, because a flag saying "register the tool" plus a
  registration that failed adds up to zero channels again.
- **A single 5xx could destroy 50 buffered traces.** `_request_with_retry`
  returned or raised immediately for every non-429, so 500/502/503/504 got zero
  retries, and `flush()`'s bare `except Exception` cleared a buffer that
  auto-flushes at 50. `502/503/504` are now retried on the existing ladder,
  `500` is opt-in per call site (passed by the four trace-ingest POSTs and
  nothing else), and the buffer survives 5xx and `httpx.RequestError` — it is
  cleared only on 4xx and serialization failures.
- **The generated `langchain` file was not an agent.** It emitted
  `agent = init_chat_model(MODEL)` — a chat completion named `agent`, with no
  tool loop — under a docstring inviting you to add tools. Binding a tool to a
  bare chat model returns `tool_calls` and empty `.content`, so following that
  advice produced an empty string. It now emits `create_agent(...)` with a real
  loop. It uses `langchain.agents.create_agent`, not
  `langgraph.prebuilt.create_react_agent`, which raises
  `LangGraphDeprecatedSinceV10` on every call and is removed in langgraph 2.0.
- **The generated `openai-agents` file died with `MaxTurnsExceeded`** on a
  realistic ticket. It now passes an explicit `max_turns` and names the cause.
- **Google ADK can deliver a skill body.** It was listed as having no prompt
  seam and refused a scaffold on that basis; the entry was wrong.

### Added

- **`decimalai init --framework pydantic-ai`** writes a runnable agent — the
  third scaffoldable framework. Pydantic AI owns a real tool loop, so it sits at
  the top delivery tier: a live run of the generated file answered with a figure
  that exists only in the skill body the model pulled through `load_skill`.

### Internal

- Version floors are enforced rather than assumed: an unfloored dev dependency
  resolved to a 2022 release whose top-level `tests/` package shadowed this
  repo's own.
- The post-publish smoke no longer asserts a defect it never observed — a
  failure to *fetch* the artifact is now reported as inconclusive rather than as
  a broken release.
- The conformance and notebook advisory lanes close their own issues when they
  go green, instead of only ever filing new ones.

## [0.11.1] — 2026-08-25

### Added

- **`decimalai.load_agent(name)` reads the system prompt you configured in the
  dashboard**, so changing it there reaches production on your agent's next run
  with no redeploy.

  ```python
  config = decimalai.load_agent("refund-bot")
  agent  = Agent(name="refund-bot", instructions=config.system_prompt)
  ```

  It is **explicit** — the prompt is never injected for you. That asymmetry with
  skills is deliberate: a skill menu is additive, so at worst it wastes a few
  hundred tokens, while a system prompt is your agent's core instruction. If we
  swapped it silently, your repo could say *"Never issue refunds over $500"*
  while the model received *"You are a helpful assistant"*, and you would have no
  way to see it.

  `config.system_prompt` is `None` only when the agent genuinely has no prompt
  set. Every failure — unknown agent, bad key, network error, timeout, an older
  backend without the route, a pin that no longer resolves — **raises** instead.
  A prompt that silently came back empty would leave your agent running with no
  instructions at all, which is worse than failing at startup.

- **`decimalai init <agent-name>` now wires the prompt into the file it writes.**
  Previously the generated LangChain agent sent no system message at all and the
  openai-agents one hardcoded *"You are &lt;name&gt;. Use the skills you are given."*,
  quietly discarding what you had typed in the dashboard. Both now use your
  actual prompt, and an agent with none still produces a file that runs.

- **A one-time warning when the agent name you passed was renamed.** Its prompt
  and skills follow the rename, but trace ingest does not — so traces keep
  landing under the old name until you update `instrument(agent_name=...)`.

## [0.11.0] — 2026-08-24

### Added

- **Skills now arrive as a cacheable prefix plus a one-line hint, instead of one
  block that changed on every request.** The routed menu is the same information
  it always was, but it is now split: a *prefix* listing every skill available to
  the agent, byte-identical from turn to turn, and a *tail* naming the one or two
  that look relevant to this particular request.

  Why it matters: the old single block was rebuilt per query, so on providers
  that merge system content it invalidated the prompt cache for everything behind
  it. A caller's 2,000-token system prompt that should have been a cache hit
  became a full miss on every request. The cost was never our own tokens — it was
  theirs. The stable half can now sit inside the cached region.

  This is automatic on LangChain; no code change. `SkillRouter.build_prompt_parts()`
  exposes it directly for anyone assembling prompts by hand. Against an older
  platform it degrades to exactly the previous behaviour.

  One visible change on LangChain: skills are injected as **two** system messages
  rather than one (stable first, hint second), both placed immediately after your
  own system message. They are kept adjacent to your own deliberately —
  `langchain_anthropic` raises `Received multiple non-consecutive system messages`
  for a system message positioned after any human or AI turn, so the intuitive
  "put the hint next to the question" placement breaks every ChatAnthropic caller.

- **`decimalai init <agent-name>` writes a runnable `agent.py`.** Creating an
  agent in the dashboard used to store a name, a description and a set of
  skills, then hand back a snippet to paste into an agent you had to have
  written already — so the product stored configuration and the user still
  built the agent. `init` now turns that configuration into a file that runs:
  the agent name bound, its assigned skills named in a comment, a model on one
  editable line, and a single example call. We generate; they run — nothing
  executes on DecimalAI's side, and the file is the user's from the moment it
  lands.

  - `--framework langchain` (default) and `--framework openai-agents`.
    Frameworks whose adapter has no prompt seam — llamaindex,
    claude_agent_sdk, crewai/autogen/otel, adk — are **refused, with the
    reason**, rather than scaffolded: a generated file for those would trace
    perfectly and deliver none of the agent's skills, silently, which is worse
    than no scaffold at all.
  - Every generated file passes `enable_skill_loader=True`. It defaults to
    False on both adapters, so a scaffold that omitted it would hand the model
    a list of skill titles it cannot read — the one thing this command has to
    get right.
  - The agent is **resolved against the API**, never invented. An unknown name
    exits with the workspace's agents (or a "did you mean" on a near miss like
    `refund_bot` vs `refund-bot`) and a link to `/agents/new`.
  - `--dry-run` prints the file instead of writing it, byte for byte.
    `--out` chooses the path; an existing file is never overwritten without
    `--force`.
  - No API key is ever written to the file: it reads `DECIMAL_API_KEY` from
    the environment. A non-default `--base-url` **is** baked in, so a file
    scaffolded against a local or self-hosted backend does not silently point
    at production.
  - `decimalai init` with no argument is unchanged — it still verifies the key
    and sends a test trace.

  The templates are checked as code, not as strings: the suite `compile()`s
  every generated file and asserts against its AST, and a subprocess smoke test
  actually runs them with only the LLM call stubbed, so a keyword the adapter
  no longer accepts fails the build instead of the user's first run.

## 0.10.4 — 2026-08-24

### Fixed

- **Skill messages the SDK injects are no longer mistaken for your system
  prompt.** Auto-detection keeps the first system message it sees and warns when
  a later one differs, on the theory that a prompt changing mid-trace is a
  dynamic template you should pin. That is right for your prompts and wrong for
  ours: the skill menu and the routing hint are two system messages by design,
  so every call emitted *"Auto-detected system prompt changed within trace"* and
  advised `install(prompts=...)` — a fix that cannot work, because the message
  that "changed" was one we added. A bare `invoke` went from 0 warnings to 1 and
  a three-turn conversation from 3 to 6.

  The same change fixes something older and worse: an agent whose code passes no
  system message of its own had the routed skill menu recorded **as** its system
  prompt — a prompt the user never wrote. Now nothing is recorded, which is the
  truth. Injected messages carry a marker in `additional_kwargs`; it reaches no
  model and costs you nothing.

- **`pydantic>=2.3`, corrected from `>=2.0`.** Before 2.3 two of our model
  fields raise `NameError` at class-definition time rather than warning, so the
  old floor admitted four releases (2.0, 2.0.3, 2.1, 2.2) on which
  `import decimalai` could not succeed at all — pip resolved happily and the
  first import died. Bisected; 2.3 is the true floor.

- **`openinference-instrumentation-anthropic` is capped below 2.0.0.** Its 2.0
  major requires `anthropic>=1.0.0` and, being uncapped, dragged `anthropic` past
  the `<1.0.0` cap three lines above it — silently reinstating the failure that
  cap exists to prevent, where the Anthropic instrumentor stops capturing the
  model turn entirely. Affects the test extras only; `anthropic` is in no runtime
  extra, so nothing a user resolves was constrained either way.

- **Registry skills attached to a single agent are now actually offered on
  `langchain` and `anthropic`.** An agent's offered set is built from org-owned
  skills scoped `workspace` plus `SkillSubscription` rows, and an agent-scope row
  matches on `agent_name`. A skill pulled from the registry belongs to another
  org, so it is never in the ambient set and reaches one agent only through that
  agent-scope row — which the resolver can match only when the router is told
  which agent it serves. Both auto-inject adapters injected without sending the
  name, so **every registry skill attached to a single agent was silently never
  offered**: no error, no empty-menu warning, just a prompt missing the skills
  the user picked. `openai_agents` and `pydantic_ai` already sent it. LangChain
  now reads the installed name at call time rather than baking it into the router
  singleton, so a later `instrument(agent_name=...)` is not ignored by a router
  built before it; the anthropic adapter's `instrument()` gains an optional
  `agent_name` keyword, and a bare repeat call deliberately does not clear a name
  already set.

- **Skills are delivered on `.stream()` and `.astream()`.** Injection ran on
  `invoke`/`ainvoke` only, so a production chat agent — which streams — received
  no skills at all, and nothing said so. Both are now patched as generator
  functions rather than plain wrappers, so the rails stay open for the whole
  consumption of the stream; a plain wrapper closes them when it hands the
  generator back, before the model call runs. `generate`/`agenerate` are
  deliberately left alone: `invoke` calls `generate` internally, so patching it
  would double-inject, and any model implementing `_stream` bypasses it anyway.
  One further delegation is guarded — when a model cannot really stream,
  LangChain's own `stream` yields `self.invoke(...)`, running the stream path
  through the invoke patch.

- **A near-miss agent name warns instead of failing silently.** A name that does
  not match an installed agent previously produced an empty menu and no signal.

- **LangChain files skill rails per run, so one run's `load_skill` is not
  another's.** Two concurrent runs shared the router singleton: run A's tool call
  loaded a skill, run B loaded nothing, B shipped first — and B reported an
  activation it never made while A's real one was lost. Both halves fired at
  once. The router now takes an ambient scope resolver: adapters register a
  callable answering which run is executing, LangChain's reads its own runnable
  config, and the reader accepts only run ids it already indexed as its own
  callbacks'. The unscoped drain could not simply be deleted — LangChain
  dispatches callbacks under `copy_context()`, so ContextVars written inside the
  runnable are invisible at trace-send, and it registers no native `load_skill`
  tool, so the call arrives from user code with no scope to pass.

- **"View full report" links no longer break on an agent name containing spaces
  or brackets.** Two sites interpolated the name raw, so the default demo agent —
  literally named `[Demo] support-agent` — produced a URL nothing can follow. Two
  other sites in the same file already quoted correctly; all four now share one
  pattern.

- **The routed skill menu no longer sits in front of your system prompt, so the
  provider prompt cache survives.** The menu is built per query, so it differs
  on every request. It was injected at position zero of the system block, which
  meant a caller's own system prompt — stable, and the thing a provider would
  otherwise cache — sat behind ~115 tokens of varying text and missed the cache
  on every call. The cost was never the menu's own tokens; it was everything
  behind it. The menu now lands after the caller's leading system instructions
  on `langchain`, after the caller's `system` on `anthropic` (content blocks and
  their `cache_control` hints are copied through untouched, so a positional
  breakpoint still marks the same prefix), and after the agent's `instructions`
  on `openai_agents`. `pydantic_ai` already behaved this way; only its docstring
  claimed otherwise. **The model now reads your instructions before the skill
  menu rather than after** — a visible change, and the one to notice if a prompt
  depended on the old order. Contract pinned in cache terms rather than index
  terms: given one caller prompt and two different queries, the bytes before the
  menu must be byte-identical.

- **`developer` counts as a system role.** OpenAI's current name for the system
  role converts to a `SystemMessage`, but the reordering above matched only
  `"system"` — so for anyone on the modern spelling the fix silently did nothing
  and the varying menu went back to byte zero.

- **Cache tokens are reported instead of being folded away.** The Claude Agent
  SDK adapter added `cache_read_input_tokens` and `cache_creation_input_tokens`
  into `input_tokens` and returned one number, so the split was destroyed at the
  source and no consumer could see cache behaviour. They are now carried as
  their own fields. `input_tokens` on that adapter is therefore SMALLER than
  before for any cached run — it is now what the provider reported. Run totals
  are no longer stamped onto the last call when per-turn frames already recorded
  cache counts, which double-counted the cache in any sum across calls.

- **Per-run skill attribution now has a floor that is true on Python 3.10.** The
  `[langchain]` extra floored `langchain-core` at 1.3.3 for every interpreter,
  but per-run attribution does not hold there on 3.10. `langchain-core` carries
  its config `ContextVar` into an async runnable body through
  `runnables/utils.py::coro_with_context`, which before 1.4.8 could only do so
  via `asyncio.create_task(..., context=)` — an argument that does not exist
  below Python 3.11. On 3.10 it fell back to a plain `create_task` and dropped
  the context, so `decimalai.langchain._ambient_run_scope()` read no
  `parent_run_id` and the Router filed every `load_skill()` unscoped. Two
  concurrent runs then cross-contaminated: measured on 1.3.3 / 3.10, one run's
  activation was lost and another reported one it never made. 1.4.8 replaced
  that branch with `context.run(asyncio.create_task, coro)`, which works on
  every interpreter. Bisected: 1.3.0–1.4.7 fail on 3.10, 1.4.8+ pass, 3.11+
  passes throughout. The floor is now stated per interpreter — `>=1.3.3` on
  3.11+, `>=1.4.8` on 3.10 — so the declared minimum is true wherever it is
  declared. Nothing changes for 3.11+ installs.

- **The `[dev]` extra no longer resolves a CVE-affected `langchain-core`.** It
  floored at 1.3.0 and described that as "CVE-clean"; CVE-2026-44843 (High,
  unsafe deserialization) affects 1.0.0–1.3.2 and is fixed in 1.3.3. The CI
  floors job had therefore been installing a vulnerable version, and `pip-audit`
  did not catch it because the audit job installs `.`, not `.[dev]`. The dev
  extra now mirrors `[langchain]` exactly, marker included.

### Changed

- **The package summary now matches the repo description.** PyPI said
  "manifest-aware agent change management" while GitHub said the lift sentence —
  two different products to a skimming reader, on the two surfaces most likely to
  be skimmed. Both now carry the lift sentence. This release is the first to
  carry it to PyPI.

- **The floors job runs on 3.10 and 3.13.** A floor can be true on one
  interpreter and false on another, and only the 3.10 leg could see the
  `langchain-core` case above. The 3.13 leg covers the mirror case: every other
  job resolves latest dependencies rather than lowest, so a floor that breaks
  only on a newer Python had nothing watching it.

## 0.10.3 — 2026-08-17

Published from CI through Trusted Publishing rather than a maintainer machine —
the first release of this package to carry a PyPI attestation.

### Added

- **A framework conformance suite that asserts the wire.** Each driver runs in
  its own process, with the real baseline recorded rather than assumed; 18 cells
  closed across span parenting, agent identity and content. A separate floating
  lane runs the same suite against latest framework releases on a schedule, so an
  upstream break surfaces without gating the merge queue.
- **A written support policy for framework versions**, and why each floor is
  where it is.

### Fixed

- **A raw-provider run produces one trace instead of one trace per call**, with
  the run boundary declared on the raw Anthropic rail.
- **Instrumenting an agent no longer writes to the user's repo.**
- **`llamaindex` no longer consumes the stream it is observing.**
- **`otel` no longer drops traces that declare nothing**, and flushes at exit.
- **`openai_agents` routes on the real query** and scopes routing per run.
- **`langchain` keys trace state per run**, and traces worker threads.
- Two floors that were fiction were corrected, and the `openai` major cap dropped.

### Removed

- **AutoGen/AG2 is no longer claimed.** The flag stays; the claim and the advice
  that installed the wrong package are gone.

## 0.10.2 — 2026-08-15

### Fixed

- **`init()` now accepts `DECIMALAI_API_KEY` as well as `DECIMAL_API_KEY`.**
  The CLI has taken both spellings since it shipped
  (`envvar=["DECIMAL_API_KEY", "DECIMALAI_API_KEY"]`), and the copyable
  install snippet on decimal.ai exports the alias — but the library read only
  `DECIMAL_API_KEY`, so following that snippet and calling `decimalai.init()`
  raised `DecimalConfigError: No API key provided` with a usable key sitting in
  the environment. Both spellings resolve now, in the same order the CLI uses:
  an explicit `api_key=` argument wins, then `DECIMAL_API_KEY`, then
  `DECIMALAI_API_KEY`. An exported-but-blank primary falls through to the alias
  instead of shadowing it. The same resolution applies to the auto-init path,
  so `DECIMAL_AUTO_TRACE=<framework>` and the bare auto-init both work with
  either name.

  `DECIMAL_API_KEY` remains the documented primary and is still the variable
  the error message names — nothing that already worked changes.

  ```bash
  export DECIMALAI_API_KEY="dai_sk_..."   # was: "No API key provided"
  python -c "import decimalai; decimalai.init()"
  ```

## 0.10.1 — 2026-08-13

### Removed

Recorded retroactively on 2026-09-05. These three `skills` subcommands were dropped in
`57d64a6` and shipped gone in this release with no entry, so a reader upgrading from
0.10.0 found them missing and nothing said why:

- `decimalai skills verify` — pushed a local benchmark bundle for the platform to
  re-judge. It moved server-side: a fleet-attested or replayed run now carries its own
  verification method, and a client-supplied bundle was a trust boundary in the wrong
  place.
- `decimalai skills attest` (hidden) — the fleet's own attestation path, never a
  customer-facing command.
- `decimalai skills spotcheck` — sampled a published run for re-grading; the same
  server-side move covers it.

Nothing replaced them in the CLI on purpose. Verification is a property of how a run
was produced, not something a caller can assert about a run afterwards.

### Fixed

- **`init(enabled=False)` is now a real kill switch.** The framework flags
  (`langchain`, `openai_agents`, `adk`, `llamaindex`, `claude_agent_sdk`,
  `otel`, `crewai`, `autogen`) were applied *outside* the `enabled` gate, so
  `init(enabled=False, langchain=True)` skipped only the client and then
  installed the adapter anyway — which calls the DecimalAI API to sync and pull
  skills, and writes `SKILL.md` files into your project. Turning the SDK off
  produced network traffic and new files on disk. The flags are inside the gate
  now: a disabled init installs no adapter, makes no API call and writes
  nothing. `enabled=True` is unchanged.

  ```python
  decimalai.init(api_key=..., enabled=False, langchain=True)  # now truly a no-op
  ```

### Changed

- **LLM judges now fail closed.** `Relevance`, `Factuality`, `Faithfulness`,
  `Toxicity` and `Conciseness` used to answer *any* evaluator failure — network
  error, revoked key, rate limit, exhausted quota, empty or unparseable
  completion — with `score=0.5, passed=True`. An outage therefore reported a
  PASS on every trace, including `Toxicity`, whose category is
  `quality:safety`. Those paths now return `passed=False, score=0.0`, keep a
  reason naming the error type, and set `metadata["evaluator_error"]` so you
  can tell an evaluator outage apart from a genuine quality failure. Same for
  the server-side path (`use_server=True`), and a backend check that omits
  `passed` no longer defaults to `True`. **If you gate a release or alert on
  these scores, expect judge outages to surface as failures instead of passing
  silently** — filter on `metadata["evaluator_error"]` to separate them.

- **The SDK no longer sends anything that identifies your machine.** Two places
  did. `skills sync` / `skills status` stamped an `install_label` that defaulted
  to your hostname; there is no default label now, and the key is omitted from
  the request body entirely unless you opt in with `DECIMALAI_INSTALL_LABEL`
  (the anonymous per-checkout `install_id` still does the drift attribution, so
  nothing about `skills status` changes). And registering an `@eval` sent the
  absolute path of your source file plus the process working directory
  (`source_location_extra.abs_path` / `.cwd_at_decoration`); only the line
  number is sent now. The repo-relative `source_location` is unchanged.

  ```bash
  export DECIMALAI_INSTALL_LABEL=ci-runner-7   # opt in, e.g. on a shared runner
  ```

- **`install()` on the framework integrations is now `instrument()`.** One word
  was doing two unrelated jobs inside one package: on a framework module it
  turned on TRACING, on `SkillRouter` it added a SKILL to a workspace. The skill
  sense is the one people arrive with — it is what every extension marketplace
  means — so the tracing one moved. `decimalai.providers.instrument()` already
  used the new name; this makes the other nine agree.

  ```python
  from decimalai.langchain import instrument   # was: install
  instrument()
  ```

  `install()` still works and still does exactly what it did, with a
  `DeprecationWarning`. `decimalai.init(langchain=True)` is unaffected and does
  not trip the warning. `SkillRouter.install()` keeps its name.

### Added

- **`router.export()`** writes a skill's files to disk without forking it —
  Export and Fork are separate questions now, so you can export something you
  only linked. See the vocabulary guide.

## 0.10.0

### Changed

- **A plan quota 429 is now terminal — `DecimalQuotaExceededError`.** A quota 429
  and a rate-limit 429 share a status code and nothing else: a rate limit clears
  in seconds, a quota does not clear until the billing period rolls over. The
  retry loop treated both as transient, so an over-quota call burned three
  attempts with backoff and then raised `DecimalRateLimitError` — a misleading
  error for a condition retrying cannot fix, after which the payload was gone.
  Measured against high-volume ingest clients: an over-quota call silently
  discarded its payload after three retries.

  The server now marks the difference with an `X-Quota-Exceeded` header naming
  the dimension. On that header the client raises immediately — no sleep, no
  retry — carrying `.dimension`, `.plan` and `.resets_in_seconds`:

  ```python
  from decimalai._client import DecimalQuotaExceededError

  try:
      client.ingest_trace(trace)
  except DecimalQuotaExceededError as e:
      print(f"{e.dimension} quota exhausted on {e.plan}; resets in {e.resets_in_seconds}s")
  ```

  **This is the breaking part:** `DecimalQuotaExceededError` is deliberately NOT
  a subclass of `DecimalRateLimitError`. Code that catches a rate limit in order
  to sleep and retry must not silently swallow a quota and re-create the
  drop-the-payload behaviour. If you catch `DecimalRateLimitError` around an
  ingest call and want the old catch-all, add `DecimalQuotaExceededError` to it.

  Older SDK versions are unaffected: the server deliberately sends no
  `Retry-After` on a quota 429, because the honest value is up to ~31 days and
  this client's `max(retry_after, …)` feeds an uncapped `time.sleep`.

### Deprecated

- **`project=` no longer reaches the wire.** `decimalai.init(project=...)`,
  `DecimalAIClient(project=...)` and the CLI's `--project` flag used to send an
  `X-Decimal-Project` header. The platform reads no such header — a trace's
  `project_id` is set only for a project-scoped API key — so every value was
  discarded on arrival and `project=` never grouped anything. Passing it now
  emits a `DeprecationWarning` and sends nothing.

  The kwarg is still accepted, so existing code keeps running. It will be
  removed in a future release. To group traces, use workspaces (resolved from
  your API key).

## [0.9.1] — 2026-07-31

### Fixed

- **Registry lookups now match the skill NAME exactly, instead of taking the top
  semantic-search hit.** `q=` ranks the whole corpus and essentially always returns
  something, so `skills pull`, `SkillRouter.fork`, `.use` and `.preview` all resolved a
  typo, a rename, or a retired skill to an *unrelated* skill — and reported success:

  ```
  $ decimalai skills pull pdf-procesing      # one-character typo
    ✓ Pulled minimax-pdf v1                  # not what was asked for
  ```

  A `SKILL.md` is instructions the agent loads and follows, so silently substituting a
  different one is a correctness bug and a supply-chain one. All four call sites now
  resolve through `_registry_resolve.find_exact` and raise `ValueError` when there is no
  exact match, listing the closest names as hints rather than guessing.

## [0.9.0] — 2026-07-23

- **Dependency split**: framework/provider integrations moved out of the
  core install into extras — `[langchain]`, `[openai]`, `[openai-agents]`,
  `[llamaindex]`, `[claude-agent-sdk]`, `[pydantic-ai]`, `[adk]`, `[langgraph]`,
  `[evals]`, `[all]`. Core deps are now just pydantic, httpx, click,
  opentelemetry, skillevaluation. Every framework import is guarded with an
  ImportError naming the extra to install.
- **`skills benchmark --trials` removed → `--runs N`** (skillevaluation ADR-0007).
  `--trials` worked by stamping per-case `trials:` into the uploaded eval.yaml for
  pass^k (a case passed only if all k rollouts passed) — an author-chosen, per-case
  knob that could inflate the delta. It is replaced by `--runs N`, a **run-level**
  query parameter on the hosted run endpoint: the whole suite runs N times, uniformly,
  and the per-case results are averaged by **mean** (the headline's expected value is
  independent of N). `--trials` is not silently ignored — passing it exits with a clear
  error echoing the equivalent `--runs` value. `--runs` no longer touches your eval.yaml.
- **`register_manifest(behavioral_policy=…)` re-documented** as a generic versioned
  policy-document surface (docstring only; the field is unchanged and still opaque —
  hashed whole or by `policy_hash`). It no longer describes itself in terms of the
  removed conversation-mode `policy_check`.
- **Progressive disclosure: native `load_skill` tool** (topk design phase 1). On
  `openai_agents` and `pydantic_ai` (they own their tool loop), enabling the skill
  loader now also registers a `load_skill(name)` tool so the agent can pull a
  surfaced skill's full body on demand — descriptions stay the cheap always-on
  tier; bodies arrive mid-turn as tool results. `anthropic`/`langchain` accept
  `enable_load_skill_tool` but stay prompt-injection (no tool loop to route the
  result); their `inject_skill_body` path now trims and budgets bodies.
- **Body guardrail**: new `SkillRouter` knobs `max_loaded_bodies` (3),
  `body_token_budget` (6000), `per_body_char_limit` (8192),
  `body_load_deadline_s` (20s) cap what body loads can add to one turn's
  context; budgets reset per fresh prompt fragment. `get_skill_body` gained
  `max_chars`/`agent_name` (server-side trim + exact offered-version resolution).
- New public `SkillRouter.load_skill(name)`, `load_skill_tool_spec()`, and
  `estimate_tokens()`; loads are recorded on the trace (`skills_loaded_by_agent`).
- Config: `init(load_skill_tool=...)` / `DECIMALAI_LOAD_SKILL_TOOL=0` kill switch.

## [0.8.0] — 2026-07-05

- `decimalai skills scan [PATH]` — local static SkillSafety scan of SKILL.md files,
  the same deterministic Tier-1 scanner the registry publish gate runs (via
  `skillevaluation.safety`). Free, no network, no API key. `--format text|json|
  github|sarif`, `--fail-on blocked|flagged|never`; exit 1 on findings.
- `decimalai skills review SKILL_NAME` — run a metered SkillSafety **deep review**
  (LLM Tier-2 intent + Tier-3 content) on a synced skill, to catch a rejection
  before publishing.
- Floors `skillevaluation>=0.4.0` (the `safety` module).

## [0.7.1] — 2026-06-26

### Added
- **Router `set_routing_id` plumbing.** The skill router/skills path now exposes
  `set_routing_id` so traces can stamp the router decision id, enabling
  offered→activated attribution (older SDK pins silently dropped `routing_id`,
  leaving the registry's `router_activated_count` at zero). Minor `cli` tweak.

## [0.7.0] — 2026-06-25

### Added
- **agentversion 0.2.0 contract-surface parity.** `extract_from_config()` and
  the public `register_manifest()` / `flush_manifest_for_ci()` now accept
  `behavioral_policy=`, `environment=`, `skills=`, and `workflow=`, and the
  exporter emits the `behavioral_policy` (multi-turn policy — a rule change diffs
  as breaking → replay/drop) and `environment` (region/infra/runtime) surfaces.
  `tool_calling_mode` and `runtime_version` are now lifted to `model_runtime`
  top-level so a tool-calling-mode change is classified breaking. The SDK
  exporter and `agentversion.contract.contract_from_components` were edited
  identically and are pinned byte-for-byte by `test_shared_contract_assembly`.
  *Cross-repo note:* the matching `agentversion` change must ship (a new release)
  and the platform must run it for the canonical jcs-sha256 hash to agree in
  production; the new surfaces are additive-only, so existing manifests keep
  their hash.
- **OTel/CrewAI/AutoGen manifests now capture the system prompt.** The OTel
  exporter harvests the system/developer prompt from span attributes
  (OpenInference `llm.input_messages.*` and GenAI `gen_ai.system_instructions`/
  `gen_ai.prompt`) into the manifest, so prompt drift is versioned for those
  frameworks. `decimalai.otel.install(prompts={...})` overrides the harvested
  (rendered) prompt with a static template to avoid per-run hash churn.
- **Repair surface (`decimalai repair` + SDK methods).** The killer workflow
  (detect → impact → **repair** → export) can now run headless. New
  `DecimalAIClient.repair_preview()` / `repair_apply()` / `get_repair_batch()`,
  top-level `decimalai.repair_preview()` / `decimalai.repair_apply()`, and a
  `decimalai repair preview|apply` CLI group over the platform `/repair`
  endpoints. `repair_apply(..., approved_rule_indices=[...])` applies a subset of
  the preview's rules. `compat-check` now points at the real `repair preview`
  command.

### Fixed
- **Programmatic / auto skill-sync no longer blind-clobbers newer remote
  edits.** `sync_to_platform()` on the background/auto path now defaults to
  `newer_wins` (was `local_wins`) and attaches a git-aware `local_updated_at` —
  file mtime, but only when it reflects a real edit. A fresh checkout resets every
  file's mtime to "now", which would spoof local as always-newer, so without a
  trustworthy timestamp the backend's `newer_wins` falls back to local-wins and a
  clone never overwrites the dashboard.
- **`init(crewai=True)` / `init(autogen=True)` / `init(otel=True)` now register
  a manifest (manifest versioning was silently off for them).** These flags wired
  a manifest-blind exporter that also fragmented one agent run into many traces
  (per-span `SimpleSpanProcessor`); they now use the manifest-capable
  `decimalai.otel` exporter (root-span buffering + manifest registration), as
  `autogen.install()` does. The LlamaIndex span handler also now registers a
  manifest from the run's model config.
- **`SkillRouter.status()` no longer reports every synced skill as
  `modified_locally`.** It read `content_hash` from a top-level key the backend
  never emits (it's nested under `latest_version`) and compared a 12-char disk
  prefix against the full 64-char hash with `==`. Now reads the nested hash and
  compares by prefix, matching `pull_missing()`.
- **`ingest_raw_trace` / `ingest_raw_traces_batch` now scrub lone UTF-16
  surrogates** before sending, like the model-based ingest paths. Raw payloads
  come from non-Python sources where un-encodable text is most likely, and an
  unscrubbed surrogate raised `UnicodeEncodeError` client-side before the
  request was built.
- **`BackgroundSender` guards its pending-futures list with a lock.** Concurrent
  `submit()` calls from multiple caller threads could lose futures via the
  read-modify-write on the pending list, so `flush()` could exit before all work
  was awaited (silent trace drop on a fast exit).
- **CLI `traces import` reports the real counts.** It read `imported`/`failed`
  from the response; the backend returns `imported_count`/`error_count`, so a
  successful import always printed "Imported 0 traces (0 failed)".
- **`compat-check` no longer prints a non-existent `decimalai repair` command**
  when it finds repairable traces; it points to the impact report instead.
- **SKILL.md frontmatter parsing handles `---` inside a value.** The closing
  fence is now matched as a line equal to `---` (YAML delimiter semantics)
  rather than a raw substring search, which previously truncated frontmatter
  whose description contained `---`.
- **`resolve_version_id` detects UUIDs strictly.** A human-friendly version
  label longer than 8 chars containing a hyphen (e.g. `release-1`) was passed to
  the backend as a version ID; it now falls through to the `vN`/number lookup
  and raises a clear error instead of an opaque 404.
- **Missing-dependency error hints point at a real install.** `install()` for
  LangChain / OpenAI Agents / OTel and `providers.instrument()` suggested
  non-existent pip extras (`decimalai[langchain]`, `decimalai[openai-agents]`,
  `decimalai[otel]`); since those deps are core, the hint is now
  `pip install decimalai`.
- **`set_routing_id()` logs a debug line when it no-ops** (no active trace), so a
  silently-dropped routing id — which would break the offered→activated join — is
  discoverable. Behavior unchanged (still a deliberate no-op, unlike its
  `log_skill_*` siblings, now documented as such).

### Changed
- **`ManifestDiffResponse` type hint + `diff_manifest()` docstring** now describe
  the real `{"diff": <ManifestDiff | None>}` envelope the route returns (with
  `message`/`verdict` variants), instead of the inner diff fields at top level.
  Type-only; no runtime behavior change.
- **`dev` extra floors `agentversion>=0.2.0`** (was `>=0.1.0`). The SDK now uses
  0.2.0-only modules (`agentversion.contract`, `agentversion.a2a`), so a 0.1.0
  resolve fails test collection.

### Removed
- **Deleted empty stub modules** that shipped but were never imported:
  `decimalai/manifest/{__init__,detector,extractor,hasher}.py` (the real manifest
  logic lives in `decimalai/schema/manifest.py`) and the unused per-command CLI
  stubs `decimalai/cli/{manifest_cmd,dataset_cmd,replay_cmd}.py` (commands live in
  `decimalai/cli/main.py`). These presented a hollow, misleading import surface.

### Documentation
- README: fixed the `@decimalai.eval` decorator path (→ `@decimalai.evals.eval`),
  the manual-tracing snippet (undefined `msgs`, raw response in `log_llm_call`),
  the OTel install row (`init(otel=True)`), added Google ADK / Anthropic Claude
  Agent SDK / direct-provider rows, and dropped the meaningless "pre-`demo`
  release" note.
- `register_manifest()` docstring now documents its `guardrails` and
  `context_config` parameters; the flagship SFT notebook uses the real
  `pull_dataset()` instead of a non-existent `export_dataset(format="openai_jsonl")`.

## [0.6.0] — 2026-06-24

### Removed
- Removed the unimplemented experiment()/compare_experiments() API. The
  agent/dataset experiment runner (`experiment()`, `run_experiment()`,
  `compare_experiments()`, the offline `Eval()` helper) and the matching
  client methods (`create_experiment`, `get_experiment`,
  `get_experiment_results`, `submit_experiment_result(s)`,
  `complete_experiment`, `compare_experiments`) backed the now-removed
  `/api/v1/experiments` endpoints, which were retired on 2026-06-24. This
  release stops the published wheel from shipping the corresponding client
  methods.

## [0.5.0] — 2026-06-14

### Added
- **Expanded CLI** (`decimalai/cli/main.py`): broader command surface for the
  SDK's day-to-day flows (+269 lines).

### Changed
- `SkillRouter` is now a **lazy top-level re-export** — importing `decimalai`
  no longer pulls the skills client (and its dependencies) unless you use it,
  keeping the base import lightweight.

### Fixed
- `disk_export` refuses to **silently overwrite** an existing export file
  (covered by `tests/test_disk_export_no_overwrite.py`).

## [0.4.0] — 2026-06-08

### Added
- **One-command demo sandbox.** `decimalai demo regression` seeds a realistic
  v1→v2 agent + trace corpus into your workspace, runs the regression check, and
  prints a deep link straight to the impact report. `decimalai demo skills`
  seeds three skills with varied effectiveness and links to the ranked registry.
  See the value in ~2 minutes, before instrumenting your own agent.
- `decimalai demo reset` removes all seeded demo data (exact `[Demo] ` match, so
  your own skills/agents are untouched).
- `decimalai init` now surfaces the demo commands in its next-steps output.

### Changed
- README leads with the demo sandbox as the fastest path to first value.
