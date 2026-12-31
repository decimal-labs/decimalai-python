"""The real Claude Code program when its agent does not work alone, run in a child (``_runner.run_scenario``).

A sub-agent or a command goes on in the background unless the agent waits for it: the program answers,
and answers again when that is over. A sub-agent's turns come in between the agent's own, a request the
API refuses comes as a message the program wrote itself, and its token counts run over a whole session.
No list of made-up messages would have said so. The bundled program does, pointed at a stand-in for the
API, with every ``query()`` traced by ``decimalai.init(claude_agent_sdk=True)``. Nothing here asserts:
``test_claude_agent_sdk_runs`` grades what comes back.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from tests.native import column as col
from tests.native._scenario_claude_agent_sdk import DISTRIBUTIONS, _env
from tests.native_loaders.stubs.anthropic_messages import (
    Refused,
    Stub,
    text_block,
    text_of,
    tool_turns,
    tool_use,
)

HELPS, DIGS = "You help.", "You dig."          # who asks: the agent, or its sub-agent "digger"
DIG = "Dig for it: "                           # what the sub-agent is asked, with the agent's own question
WAIT, FOUND, ANSWER = "I have asked, one moment.", "Archive: shipped 3 May", "It shipped on 3 May."

BACKGROUND, WAITED_FOR = "a sub-agent", "a sub-agent it waits for"
COMMAND, SKILL = "a command left running", "a skill with an agent of its own"
REFUSED, DIGGER_REFUSED, NO_TURNS_LEFT = "its model refuses", "the sub-agent's model refuses", "no turns left"
#: What the agent asks for on the way to its answer, by the question. Each is one ``query()``.
ON_THE_WAY: Dict[str, Any] = {
    BACKGROUND: ("Agent", {"subagent_type": "digger"}),
    WAITED_FOR: ("Agent", {"subagent_type": "digger", "run_in_background": False}),
    COMMAND: ("Bash", {"command": "sleep 0.3", "description": "dig", "run_in_background": True}),
    SKILL: ("Skill", {"skill": "dig"}),
    REFUSED: None,
    DIGGER_REFUSED: ("Agent", {"subagent_type": "digger"}),
    NO_TURNS_LEFT: ("Read", {"file_path": "orders.txt"}),
}
#: One conversation, question by question. The second is asked while the first one's sub-agent digs.
FIRST, SECOND, THIRD = "the first question", "the second question", "the third question"
CONVERSATION = {FIRST: ("Agent", {"subagent_type": "digger"}), SECOND: None, THIRD: None}

SKILL_MD = "---\nname: dig\ndescription: Digs.\ncontext: fork\nagent: digger\n---\n" + DIG + SKILL + "\n"


class API(Stub):
    """Answers by who asks, what about, and what that one was told so far."""

    def __init__(self) -> None:
        super().__init__([])
        self.answered: Counter = Counter()  # requests by (question, who asked)
        self.spoke = {question: threading.Event() for question in [*ON_THE_WAY, *CONVERSATION]}
        self.dug = threading.Event()  # the first question's sub-agent has reported

    def decide(self, body: dict) -> Any:
        system, told = text_of(body.get("system")), text_of(body.get("messages"))
        who = next((who for who in (HELPS, DIGS) if who in system), None)
        asked = [question for question in self.spoke if f"«{question}»" in told]
        if who is None or not asked:
            return [text_block("ok")], "end_turn"
        question = asked[-1]
        if (question, who) in ((REFUSED, HELPS), (DIGGER_REFUSED, DIGS)):
            raise Refused(400, "invalid_request_error", "no such model")
        self.answered[f"{question}: {who}"] += 1
        if who == DIGS:
            if not tool_turns(body):
                return [tool_use("Read", {"file_path": str(Path.cwd() / "orders.txt")})], "tool_use"
            if question in (BACKGROUND, FIRST):  # it takes longer than the agent's next turn
                self.spoke[SECOND if question == FIRST else question].wait(20)
                if question == FIRST:
                    self.dug.set()
            return [text_block(FOUND)], "end_turn"
        way = ON_THE_WAY.get(question) or CONVERSATION.get(question)
        if way and not tool_turns(body):
            name, given = way
            if name == "Agent":
                given = {**given, "description": "dig", "prompt": f"{DIG}«{question}»"}
            return [tool_use(name, given)], "tool_use"
        self.spoke[question].set()
        if question == SECOND:  # its answer comes after that report, or the report could miss its run
            self.dug.wait(20)
            time.sleep(1)
        waits = "Async agent launched" in told or "running in background" in told
        return [text_block(WAIT if waits and "<task-notification>" not in told else ANSWER)], "end_turn"


def _options(url: str, **more: Any) -> Any:
    from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions

    return ClaudeAgentOptions(
        cwd=str(Path.cwd()), system_prompt=HELPS, model="support-model", setting_sources=["project"], skills="all",
        permission_mode="bypassPermissions", env=_env(url), max_turns=more.pop("max_turns", 6),
        agents={"digger": AgentDefinition(description="Digs.", prompt=DIGS, model="haiku")}, **more)


def runs(ctx: dict) -> dict:
    """Every question as a ``query()`` of its own, and the conversation, all through one stand-in."""
    s = col.Session("claude-agent-sdk", distributions=DISTRIBUTIONS, claude_agent_sdk=True, agent_name="support")
    import claude_agent_sdk

    from decimalai.claude_agent_sdk import trace_stream

    results: Dict[str, List[Any]] = {}
    raised: Dict[str, str] = {}

    async def read(question: str, stream: Any) -> None:
        results[question] = []
        try:
            async for message in stream:
                if isinstance(message, claude_agent_sdk.ResultMessage):
                    results[question].append(message.result)
        except Exception as error:  # noqa: BLE001 - what the caller sees, handed back
            raised[question] = str(error)

    async def alone(question: str, url: str, some: asyncio.Semaphore) -> None:
        async with some:
            options = _options(url, max_turns=1 if question == NO_TURNS_LEFT else 6)
            await read(question, claude_agent_sdk.query(prompt=f"«{question}»", options=options))

    async def conversation(url: str) -> None:
        options = _options(url)
        async with claude_agent_sdk.ClaudeSDKClient(options=options) as client:
            for question in CONVERSATION:
                await client.query(f"«{question}»")
                await read(question, trace_stream(client.receive_response(), user_input=f"«{question}»", options=options))

    async def everything(url: str) -> None:
        some = asyncio.Semaphore(3)  # each is a program of its own
        await asyncio.gather(conversation(url), *(alone(question, url, some) for question in ON_THE_WAY))

    folder = Path.cwd()
    (folder / "orders.txt").write_text("4312 shipped\n")
    skill = folder / ".claude" / "skills" / "dig" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(SKILL_MD.replace(DIG + SKILL, f"{DIG}«{SKILL}»"))
    with API() as api:
        s.run(lambda run: asyncio.run(everything(api.url)))
        s.notes.update(results=results, raised=raised, requests=dict(api.answered))
    return s.result()
