"""What a built LangChain agent says about itself, read without running it.

Used by ``decimalai.flush_manifest_for_ci(chain=...)``. A pull request's check compares the
version CI registers with the one the agent's own runs registered, so both have to describe
the agent the same way: by the calls it makes. A run sees its calls
(``decimalai/langchain.py``); this works out from the built agent what they would be. The
parameters come from LangChain's own functions, and the tools, the model and the answer's
format are taken from them by the functions a run uses.

``create_agent`` and ``create_react_agent`` keep all that in the closure of the graph's
model step; LangChain offers no public way to it. When a release moves it, or when a
middleware or the graph's own code decides a part while the agent runs, that part is
reported as unread (``AgentOnPaper.unread``), never as absent.

Nothing of the agent's own code is called: no hook, no prompt function, no model.
See ``tests/test_a_version_records_the_agent.py``.
"""

from __future__ import annotations

import dis
import functools
import inspect
import logging
import sysconfig
import types
from itertools import islice
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from ..schema.manifest import tools_offered
from ._lc_compat import (
    declared_model,
    declared_tools_and_output,
    extract_message_content,
)

logger = logging.getLogger("decimalai.langchain.introspect")


class AgentOnPaper(NamedTuple):
    """An agent's parts as ``extract_from_config`` takes them, and what could not be told."""

    tools: List[Dict[str, Any]]
    prompts: Dict[str, str]
    models: Dict[str, Dict[str, Any]]
    output_schema: Optional[Dict[str, Any]]
    #: Which of "tools", "model", "prompt" and "output_schema" the above may not say, or not in full.
    unread: List[str]


def introspect_chain(chain: Any) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, Dict[str, Any]]]:
    """``(tools, prompts, models)`` of a built agent, empty where they can't be told. See `read_agent`."""
    return read_agent(chain)[:3]


def read_agent(chain: Any, agent_name: Optional[str] = None) -> AgentOnPaper:
    """The tools, prompt, model and answer format of a built agent.

    Reads what ``create_agent`` and ``create_react_agent`` return, chains
    (``prompt | model.bind_tools(...)``), graphs built by hand, and older objects with
    ``.tools``, ``.llm`` and ``.prompt``. For a graph of several agents: all their tools,
    and the model and prompt they share; of several with an ``agent_config()``, the one
    called ``agent_name``.
    """
    reading = _Reading()
    try:
        asks, stopped = list(_asks(chain, reading)), False
    except Exception:
        logger.debug("could not read a %s", type(chain).__name__, exc_info=True)
        asks, stopped = [], True
    if not asks and not reading.tool_steps:
        return _read_attributes(chain)

    # The agent's own calls are the ones its agent_config() wraps, else the ones that
    # offer tools: `CallbackHandler._note_call`.
    configured = [ask for ask in asks if ask.agent == agent_name and agent_name] or [ask for ask in asks if ask.agent]
    own = configured or [ask for ask in asks if ask.tools] or asks
    tools = {tool["name"]: tool for ask in own for tool in ask.tools}
    models, prompts, formats = [ask.model for ask in own], [ask.prompt for ask in own], [ask.output for ask in own]
    decided_later = {part for ask in own for part in ask.decided_later}
    unread = []
    in_code = not tools and not configured and not reading.tool_steps and (reading.code_tools or reading.code_names_tools)
    if stopped or in_code or "tools" in decided_later:
        unread.append("tools")
    if not tools and not configured:
        # No call is known to offer any: a step's own code binds them, or calls them.
        tools = {tool["name"]: tool for tool in tools_offered([_convert(tool) for tool in reading.tool_steps or reading.code_tools])}
    if not models or models[0] is None or models != models[:1] * len(models) or "model" in decided_later:
        unread.append("model")
    if not prompts or not prompts[0] or set(prompts) != {prompts[0]}:
        unread.append("prompt")
    if not formats or formats != formats[:1] * len(formats) or "output_schema" in decided_later:
        unread.append("output_schema")
    return AgentOnPaper(
        tools=list(tools.values()),
        prompts={} if "prompt" in unread else {"system": prompts[0] or ""},
        models={} if "model" in unread else {"default": models[0] or {}},
        output_schema=None if "output_schema" in unread else formats[0],
        unread=unread,
    )


# ─────────────────────────────────────────────────────────────────────
# The model calls a built agent holds
# ─────────────────────────────────────────────────────────────────────


class _Ask(NamedTuple):
    """One place where the agent asks a model."""

    tools: List[Dict[str, Any]]
    model: Optional[Dict[str, Any]]
    output: Optional[Dict[str, Any]]
    #: The system prompt, when it is the same on every call. None also when there seems to
    #: be none: the question may bring one along.
    prompt: Optional[str] = None
    #: What a middleware may set anew on each call: "tools", "model", "output_schema".
    decided_later: Set[str] = set()
    #: The ``agent_config()`` agent whose call it is.
    agent: Optional[str] = None


class _Reading:
    """What was met on the way."""

    def __init__(self) -> None:
        #: The code read so far, by who it is. Kept, so that nothing else gets the same id.
        self.seen: Dict[Any, Any] = {}
        #: The tools that the graph's tool steps can call.
        self.tool_steps: List[Any] = []
        #: The tools that the code of other steps uses; and whether it does anything with tools.
        self.code_tools: List[Any] = []
        self.code_names_tools = False

    def is_new(self, part: Any) -> bool:
        key = (id(part.__func__), id(part.__self__)) if isinstance(part, types.MethodType) else id(part)
        if key in self.seen or len(self.seen) >= 1000:
            return False
        self.seen[key] = part
        return True


def _asks(part: Any, reading: _Reading, prompt: Optional[str] = None, given: Optional[Dict[str, Any]] = None) -> Iterator[_Ask]:
    """Every place where ``part`` asks a model. ``given`` is what was bound to the call on the way."""
    given = given or {}
    if isinstance(getattr(part, "nodes", None), dict):                       # a graph
        yield from _asks_of_graph(part, reading)
    elif not _is_runnable(part) and not _is_function(part):
        return
    elif isinstance(getattr(part, "steps", None), (list, tuple)):            # prompt | model | parser
        before = None
        for step in part.steps:
            yield from _asks(step, reading, prompt=_prompt_of(before))
            before = step
    elif getattr(part, "fallbacks", None) is not None:                       # model.with_fallbacks([...])
        yield from _asks(part.runnable, reading, prompt, given)
    elif getattr(part, "bound", None) is not None:                           # model.bind_tools(...), a graph's step
        yield from _asks(part.bound, reading, prompt, {**(getattr(part, "kwargs", None) or {}), **given})
    elif hasattr(part, "_llm_type"):                                         # a model
        settings = _call_settings(part, given)
        tools, output = declared_tools_and_output(settings, given)
        yield _Ask(tools, declared_model(settings, getattr(part, "_serialized", None)), output, prompt)
    elif reading.is_new(part):
        # A step's code, or a runnable that holds others: a branch, a map, RunnablePassthrough.assign().
        if _is_function(part) and not _is_langchains(part):
            reading.code_names_tools |= any("tool" in name.lower() for name in _names_in(part))
        for held in map(_as_code, _flat(_used_by(part) if _is_function(part) else vars(part).values())):
            if _is_a_tool(held):         # and whom a tool asks isn't this agent
                reading.code_tools.append(held)
            elif not _is_function(held) or _is_worth_reading(held, part):
                yield from _asks(held, reading, None if _is_function(part) else prompt)


def _call_settings(model: Any, given: Dict[str, Any]) -> Dict[str, Any]:
    """What LangChain tells a callback about a call of ``model``: its ``invocation_params``."""
    given = {name: value for name, value in given.items() if not name.endswith("structured_output_format") and name != "stop"}
    if hasattr(model, "_get_invocation_params"):
        return model._get_invocation_params(stop=None, **given)
    return {**model.dict(), **given}


def _asks_of_graph(graph: Any, reading: _Reading) -> Iterator[_Ask]:
    steps = [getattr(node, "bound", None) or getattr(node, "runnable", None) for node in graph.nodes.values()]
    built = {step: _closure_of(getattr(step, "func", None)) for step in steps if step is not None}
    for step in built:
        if isinstance(getattr(step, "tools_by_name", None), dict):
            reading.tool_steps += step.tools_by_name.values()
    # A graph LangChain built has one step that asks the agent's model. What its middleware
    # asks another model, such as for a summary, isn't the agent's.
    ready_made = [holds for holds in built.values() if "default_tools" in holds and "_execute_model_sync" in holds]
    react = [holds for holds in built.values() if "static_model" in holds]
    if ready_made:
        yield from (_ask_of_create_agent(holds, reading) for holds in ready_made)
    elif react:
        for holds in react:
            wanted = [_format_of(other["response_format"], holds["static_model"], reading)
                      for other in built.values() if other.get("response_format") is not None]
            for ask in _asks(holds["static_model"], reading):
                yield ask._replace(output=wanted[0] if wanted else ask.output)
    else:
        for step in built:
            if not hasattr(step, "tools_by_name"):
                yield from _asks(step, reading)


def _ask_of_create_agent(holds: Dict[str, Any], reading: _Reading) -> _Ask:
    """The call ``create_agent``'s model step makes, put together by LangChain as in a run."""
    from langchain.agents.middleware.types import ModelRequest

    request = ModelRequest(
        model=holds["model"], tools=holds["default_tools"], system_message=holds["system_message"],
        response_format=holds["initial_response_format"], messages=[], tool_choice=None, state={"messages": []}, runtime=None)
    wrapped_by = _middleware_in(holds.get("wrap_model_call_handler"))
    for middleware in wrapped_by:
        # Deep Agents': which of its file and shell tools the agent's storage can serve. It asks on every call.
        served = getattr(middleware, "_filter_unsupported_tools_and_apply_prompt", None)
        request = served(request) if callable(served) else request
    asked, _format = _closure_of(holds["_execute_model_sync"])["_get_bound_model"](request)
    (ask,) = _asks(asked, reading)
    message = holds["system_message"]
    prompt, decided_later = extract_message_content(message) if message is not None else None, set()
    for middleware in wrapped_by:
        ours = getattr(middleware, "agent_config", None)
        if hasattr(ours, "_template"):
            prompt, ask = ours._template(), ask._replace(agent=ours.name)      # the saved prompt, as a run records it
            continue
        sets = _set_by(middleware)
        decided_later |= sets - {"prompt"}
        if "prompt" in sets:
            prompt = None
    return ask._replace(prompt=prompt, decided_later=decided_later)


def _format_of(wanted: Any, asked: Any, reading: _Reading) -> Optional[Dict[str, Any]]:
    """``create_react_agent(response_format=...)`` asks the same model for it in a call of its own."""
    model = asked.steps[-1]
    model = getattr(model, "bound", None) or model
    asks = _asks(model.with_structured_output(wanted[1] if isinstance(wanted, tuple) else wanted), reading)
    return next((ask.output for ask in asks), None)


def _prompt_of(step: Any) -> Optional[str]:
    """The system prompt that ``step`` puts before the model's question, when it is the same on every call."""
    if step is None:
        return None
    for held in _closure_of(getattr(step, "func", None)).values():           # create_react_agent(prompt="...")
        if getattr(step, "name", None) == "Prompt" and getattr(held, "type", None) == "system":
            return extract_message_content(held)
    for message in getattr(step, "messages", None) or ():                     # ChatPromptTemplate
        if getattr(message, "type", None) == "system":
            return extract_message_content(message)
        if type(message).__name__ == "SystemMessagePromptTemplate":
            filled = {**(getattr(message.prompt, "partial_variables", None) or {}), **(step.partial_variables or {})}
            if set(message.input_variables) - set(filled) or any(callable(value) for value in filled.values()):
                return None
            return extract_message_content(message.format(**{name: filled[name] for name in message.input_variables}))
    return None


# ─────────────────────────────────────────────────────────────────────
# Steps and middleware written as code: read, never called
# ─────────────────────────────────────────────────────────────────────


def _middleware_in(handler: Any) -> List[Any]:
    """The middleware whose ``wrap_model_call`` hooks LangChain chained into ``handler``."""
    found: Dict[int, Any] = {}
    queue, seen = [handler], set()
    while queue:
        func = queue.pop()
        if func is None or id(func) in seen:
            continue
        seen.add(id(func))
        owner = getattr(func, "__self__", None)
        if hasattr(owner, "wrap_model_call"):
            found.setdefault(id(owner), owner)
        else:
            queue += [getattr(func, "__wrapped__", None), *(held for held in _closure_of(func).values() if callable(held))]
    return list(found.values())


#: What a middleware can set on a model call, and the part of a version it changes.
_SETTINGS = {"system_message": "prompt", "system_prompt": "prompt", "tools": "tools", "model": "model",
             "model_settings": "model", "response_format": "output_schema", "messages": "", "tool_choice": "", "state": ""}


def _set_by(middleware: Any) -> Set[str]:
    """What a middleware's code sets on a model call, of "prompt", "tools", "model" and "output_schema"."""
    sets: Set[str] = set()
    queue: List[Any] = [middleware.wrap_model_call, middleware.awrap_model_call]
    seen: Set[int] = set()
    while queue:
        func = queue.pop()
        code = _plain(func)
        if code is None or id(code) in seen:
            continue
        seen.add(id(code))
        words = _words(code.__code__)
        named = words.keywords if {"override", "replace"} & words.names else set()        # request.override(model=...)
        if _is_langchains(code):
            # LangChain's own change the model after a failure, or offer fewer of the same tools.
            named = named & {"system_message", "system_prompt"}
        else:
            named = named | words.assigned                                                # request.model = ...
            if words.spreads and "override" in words.names:                               # request.override(**changes)
                named |= words.texts
                named = named if named & set(_SETTINGS) else set(_SETTINGS)               # named somewhere else
        sets |= {_SETTINGS[name] for name in named & set(_SETTINGS)}
        queue += [used for used in _used_by(func) if _is_function(used) and _is_worth_reading(used, func)]
    return sets - {""}


def _used_by(func: Any) -> List[Any]:
    """What a function's code names: in its closure, its module, or the object it belongs to."""
    if isinstance(func, functools.partial):
        return [func.func, *func.args, *func.keywords.values()]
    code, owner = _plain(func), getattr(func, "__self__", None)
    if code is None:
        return []
    names = _names_in(func)
    used = [*_closure_of(code).values(), *(code.__globals__[name] for name in names if name in code.__globals__)]
    if owner is not None:
        used.append(owner)
        methods = (inspect.getattr_static(type(owner), name, None) for name in names)
        used += [types.MethodType(method, owner) for method in methods if isinstance(method, types.FunctionType)]
    # `self.llm`, `settings.llm`: one level into what isn't itself a part of an agent.
    for thing in list(used):
        if not _is_runnable(thing) and not _is_function(thing) and not isinstance(thing, type):
            inside = getattr(thing, "__dict__", None) or {}
            used += [inside[name] for name in names if name in inside]
    return used


def _plain(func: Any) -> Optional[types.FunctionType]:
    """The function under a method or a decorator."""
    func = inspect.unwrap(getattr(func, "__func__", func))
    return func if isinstance(func, types.FunctionType) else None


def _names_in(func: Any) -> Set[str]:
    code = _plain(func)
    return _words(code.__code__).names if code is not None else set()


class _Words(NamedTuple):
    """The words of a function's code, its inner functions' included."""

    names: Set[str]         # it uses
    keywords: Set[str]      # it passes, f(model=...)
    texts: Set[str]         # written in it
    assigned: Set[str]      # attributes it sets
    spreads: bool           # whether it passes keywords as f(**changes)


def _words(code: types.CodeType) -> _Words:
    steps = list(dis.get_instructions(code))
    words = _Words(set(code.co_names), {word for texts in code.co_consts if isinstance(texts, tuple) for word in texts if isinstance(word, str)},
                   {text for text in code.co_consts if isinstance(text, str)},
                   {step.argval for step in steps if step.opname == "STORE_ATTR"}, any(step.opname == "CALL_FUNCTION_EX" for step in steps))
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            words = _Words(*(mine | theirs for mine, theirs in zip(words, _words(constant))))
    return words


def _closure_of(func: Any) -> Dict[str, Any]:
    """{name: value} of what a function encloses."""
    func = getattr(func, "__func__", func)
    held = {}
    for name, cell in zip(getattr(getattr(func, "__code__", None), "co_freevars", ()), getattr(func, "__closure__", None) or ()):
        try:
            held[name] = cell.cell_contents
        except ValueError:      # not assigned yet
            pass
    return held


def _is_langchains(func: Any) -> bool:
    module = getattr(getattr(func, "func", func), "__module__", None) or ""
    return module.startswith(("langchain", "langgraph", "deepagents"))


def _is_worth_reading(func: Any, user: Any) -> bool:
    """Whether to follow ``user``'s code into ``func``: not into a library the agent is written with."""
    if any(func is held for held in _closure_of(_plain(user)).values()):
        return True
    code, by = _plain(getattr(func, "func", func)), _plain(getattr(user, "func", user))
    if code is None or by is None:
        return code is not None
    package = (code.__module__ or "").partition(".")[0]
    return package == (by.__module__ or "").partition(".")[0] or not code.__code__.co_filename.startswith(_LIBRARIES)


_LIBRARIES = tuple({sysconfig.get_path(kind) for kind in ("stdlib", "platstdlib", "purelib", "platlib")} - {None})


def _flat(things: Any, levels: int = 3) -> Iterator[Any]:
    """The things in lists and dicts of things; the first few of a long one."""
    for thing in islice(things, 200):
        if isinstance(thing, (dict, list, tuple)):
            if levels:
                yield from _flat(thing.values() if isinstance(thing, dict) else thing, levels - 1)
        else:
            yield thing


def _as_code(thing: Any) -> Any:
    """An object that can be called is a step like a function: ``class Assistant: def __call__(self, state)``."""
    call = getattr(type(thing), "__call__", None)
    if isinstance(call, types.FunctionType) and not (_is_function(thing) or _is_runnable(thing) or isinstance(thing, type)):
        return types.MethodType(call, thing)
    return thing


def _is_function(thing: Any) -> bool:
    return isinstance(thing, (types.FunctionType, types.MethodType, functools.partial))


def _is_runnable(thing: Any) -> bool:
    from langchain_core.runnables import Runnable

    return issubclass(type(thing), Runnable)


def _is_a_tool(thing: Any) -> bool:
    from langchain_core.tools import BaseTool

    return issubclass(type(thing), BaseTool)


def _convert(tool: Any) -> Dict[str, Any]:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    try:
        return convert_to_openai_tool(tool)
    except Exception:       # inputs that no JSON schema describes, such as a callback
        return {"name": tool.name, "description": tool.description}


# ─────────────────────────────────────────────────────────────────────
# Older objects: `.tools`, `.llm`, `.prompt`, at the top or a few wrappers down
# ─────────────────────────────────────────────────────────────────────


def _read_attributes(chain: Any) -> AgentOnPaper:
    tools, prompts, models = _extract_tools(chain), _extract_prompts(chain), _extract_models(chain)
    found = {"tools": tools, "model": models, "prompt": prompts, "output_schema": None}
    return AgentOnPaper(tools, prompts, models, None, [part for part, value in found.items() if not value])


def _extract_tools(chain: Any) -> List[Dict[str, Any]]:
    """Return a list of {name, schema} dicts for every tool on the chain.

    Looks at chain.tools, chain.agent.tools, chain.bound.tools (Runnables
    sometimes wrap things in `.bound`), and chain.steps[-1].tools.
    """
    candidates = _collect_attr(chain, "tools")
    if not candidates:
        return []

    out: List[Dict[str, Any]] = []
    seen_names = set()
    for tool in candidates:
        name = getattr(tool, "name", None)
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        out.append({"name": name, "schema": _tool_schema(tool)})
    return out


def _tool_schema(tool: Any) -> Dict[str, Any]:
    """Best-effort JSON schema for a LangChain tool's args."""
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is None:
        return {}
    # Pydantic v2
    if hasattr(args_schema, "model_json_schema"):
        try:
            return args_schema.model_json_schema()
        except Exception:
            pass
    # Pydantic v1 fallback
    if hasattr(args_schema, "schema"):
        try:
            return args_schema.schema()
        except Exception:
            pass
    return {}


# ─────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────


def _extract_prompts(chain: Any) -> Dict[str, str]:
    """Return {section_name: text} for prompts on the chain.

    Prompts can come from chain.prompt (BasePromptTemplate) or be embedded
    in chain.messages / chain.input_variables for chat templates.
    """
    prompt_obj = _walk_for_attr(chain, "prompt") or _walk_for_attr(chain, "messages")
    if prompt_obj is None:
        return {}

    # ChatPromptTemplate has .messages — a list of message templates
    messages = getattr(prompt_obj, "messages", None)
    if messages:
        parts: List[str] = []
        for m in messages:
            content = _message_template_to_text(m)
            if content:
                parts.append(content)
        if parts:
            return {"system": "\n\n".join(parts)}

    # PromptTemplate has .template directly
    template = getattr(prompt_obj, "template", None)
    if isinstance(template, str):
        return {"system": template}

    return {}


def _message_template_to_text(message: Any) -> Optional[str]:
    """Render a single message template as text. Best effort."""
    prompt = getattr(message, "prompt", None)
    if prompt is not None:
        text = getattr(prompt, "template", None)
        if isinstance(text, str):
            return text
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    return None


# ─────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────


def _extract_models(chain: Any) -> Dict[str, Dict[str, Any]]:
    """Return {key: {provider, model, ...}} for LLMs on the chain."""
    llm = _walk_for_attr(chain, "llm") or _walk_for_attr(chain, "model")
    if llm is None:
        return {}

    model_name = (
        getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
        or getattr(llm, "deployment_name", None)
    )
    if not model_name:
        return {}

    return {
        "default": {
            "provider": _infer_provider(llm),
            "model": model_name,
            "temperature": getattr(llm, "temperature", None),
            "max_tokens": getattr(llm, "max_tokens", None),
        }
    }


def _infer_provider(llm: Any) -> str:
    """Guess the provider from the LLM class name. ChatOpenAI → openai, etc."""
    class_name = type(llm).__name__.lower()
    for hint, provider in (
        ("openai", "openai"),
        ("anthropic", "anthropic"),
        ("vertex", "google"),
        ("google", "google"),
        ("gemini", "google"),
        ("mistral", "mistral"),
        ("cohere", "cohere"),
        ("groq", "groq"),
        ("ollama", "ollama"),
    ):
        if hint in class_name:
            return provider
    return "unknown"


# ─────────────────────────────────────────────────────────────────────
# Walk helpers — LangChain wraps things in lots of nesting (Runnables,
# AgentExecutors, RunnableBindings). Both `_collect_attr` and
# `_walk_for_attr` try a small fixed set of common paths and stop on
# first hit, rather than doing infinite recursion.
# ─────────────────────────────────────────────────────────────────────


# A few common paths where LangChain wraps the real object.
# Ordered most-likely-first.
_NESTING_ATTRS = ("agent", "bound", "first", "last", "runnable", "llm_chain")


def _walk_for_attr(chain: Any, attr: str, max_depth: int = 4) -> Any:
    """Return chain.<attr> or chain.<nested>.<attr>, walking common LangChain wrappers."""
    if chain is None:
        return None
    value = getattr(chain, attr, None)
    if value is not None:
        return value
    if max_depth <= 0:
        return None
    for nest in _NESTING_ATTRS:
        nested = getattr(chain, nest, None)
        if nested is None:
            continue
        result = _walk_for_attr(nested, attr, max_depth - 1)
        if result is not None:
            return result
    # Also walk chain.steps if present (RunnableSequence)
    steps = getattr(chain, "steps", None)
    if isinstance(steps, (list, tuple)):
        for step in steps:
            result = _walk_for_attr(step, attr, max_depth - 1)
            if result is not None:
                return result
    return None


def _collect_attr(chain: Any, attr: str, max_depth: int = 4) -> List[Any]:
    """Like _walk_for_attr but expects a list value and returns it flat."""
    value = _walk_for_attr(chain, attr, max_depth)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set)):
        return list(value)
    return [value]
