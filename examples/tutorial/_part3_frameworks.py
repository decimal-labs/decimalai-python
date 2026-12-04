"""Framework cells for the order-support Colabs."""

FRAMEWORKS = {
    "openai": {
        "title": "OpenAI SDK",
        "reuse": "Keep your client and Responses loop. Use `support.run()` for the instructions and skill tools, and use `run.atool_result()` to handle the skill calls.",
        "install": '"decimalai[openai]"',
        "provider_key": "OPENAI_API_KEY",
        "agent": '''import json

from openai import AsyncOpenAI
from decimalai.openai import agent_config

client = AsyncOpenAI()
support = agent_config(AGENT_NAME)  # Read the saved prompt and skills from DecimalAI.

order_tool = {
    "type": "function",
    "name": "lookup_order",
    "description": lookup_order.__doc__,
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}''',
        "ask": '''async with support.run(question) as run:
    items = [run.message]
    for _ in range(8):
        response = await client.responses.create(
            model="gpt-5.4-mini",
            instructions=run.system,  # DecimalAI's prompt and skills menu.
            input=items,
            tools=[order_tool, *run.response_tools],
        )
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            break
        items.extend(response.output)
        for call in calls:
            skill_result = await run.atool_result(call)  # DecimalAI handles load_skill.
            if skill_result is not None:
                items.append(skill_result)
                continue
            if call.name != "lookup_order":
                raise ValueError(f"Unexpected tool: {call.name}")
            items.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": lookup_order(**json.loads(call.arguments)),
            })
    else:
        raise RuntimeError("The agent did not finish after eight model calls.")
return response.output_text''',
    },
    "anthropic": {
        "title": "Anthropic SDK",
        "reuse": "Keep your client and Tool Runner. Use `support.run()` to get the instructions, and append its skill tools to your own.",
        "install": '"decimalai[anthropic]"',
        "provider_key": "ANTHROPIC_API_KEY",
        "agent": '''from anthropic import AsyncAnthropic, beta_async_tool
from decimalai.anthropic import agent_config

@beta_async_tool(name="lookup_order")
async def order_tool(order_id: str) -> str:
    """Look up an order by ID."""
    return lookup_order(order_id)

client = AsyncAnthropic()
support = agent_config(AGENT_NAME)''',
        "ask": '''async with support.run(question) as run:
    runner = client.beta.messages.tool_runner(
        model="claude-haiku-5-5",
        max_tokens=4096,
        max_iterations=8,
        system=run.system,  # DecimalAI's prompt and skills menu.
        tools=[order_tool, *run.tools],
        messages=[run.message],
    )
    answer = await runner.until_done()
return "".join(block.text for block in answer.content if block.type == "text")''',
    },
    "langchain": {
        "title": "LangChain",
        "reuse": "Keep your model and tools. Add `support.middleware` to `create_agent()`.",
        "install": '"decimalai[langchain]" langchain-openai',
        "provider_key": "OPENAI_API_KEY",
        "agent": '''from langchain.agents import create_agent
from decimalai.langchain import agent_config

support = agent_config(AGENT_NAME)
agent = create_agent(
    "openai:gpt-5.4-mini",
    tools=[lookup_order],
    middleware=[support.middleware],  # DecimalAI adds its prompt, skills, and load_skill.
)''',
        "ask": '''result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
return result["messages"][-1].text''',
    },
    "claude_agent_sdk": {
        "title": "Claude Agent SDK",
        "reuse": "Keep your `ClaudeAgentOptions` and tools. Start the run with `support.run()` and pass your options to `run.query()`.",
        "install": '"decimalai[claude-agent-sdk]>=0.29.5"',
        "provider_key": "ANTHROPIC_API_KEY",
        "eval_target": "support",
        "eval_runner": ", run=ask",
        "agent": '''from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, create_sdk_mcp_server, tool
from decimalai.claude_agent_sdk import agent_config

@tool("lookup_order", "Look up an order by ID.", {"order_id": str})
async def order_tool(args):
    return {"content": [{"type": "text", "text": lookup_order(args["order_id"])}]}

support = agent_config(AGENT_NAME)
options = ClaudeAgentOptions(
    model="claude-haiku-5-5",
    mcp_servers={"orders": create_sdk_mcp_server("orders", tools=[order_tool])},
    allowed_tools=["mcp__orders__lookup_order"],
    tools=[],  # Only use the in-process tools registered for this example.
    setting_sources=[],
    verbatim_prompts=True,
)''',
        "ask": '''answer = None
async with support.run(question) as run:
    async for message in run.query(options=options):  # DecimalAI adds its prompt and load_skill.
        if isinstance(message, ResultMessage):
            answer = message.result
if answer is None:
    raise RuntimeError("Claude completed without an answer.")
return answer''',
    },
}
