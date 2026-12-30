"""One CrewAI job, one run, however the program starts it.

The OpenInference instrumentor opens a job's steps around ``Crew.kickoff()``,
``Task._execute_core()`` and ``Agent.kickoff()``, which leaves two ways to start a job out:

* CrewAI's native async path (``Crew.akickoff()``, ``Agent.akickoff()``, ``Agent.kickoff()``
  inside an event loop) runs none of the three, so nothing held its model calls together: each
  one was a run of its own, with no crew and no agent in it.
* ``Crew(stream=True).kickoff()`` hands back a stream at once and runs the crew in a second
  ``kickoff()``. The first was a run too, with no model call and the stream object's name as
  its answer.

:func:`install` gives the async methods the step their sync twin has, and leaves the call that
only hands back a stream out. A step says what the instrumentor's own wrapper says of the same
job, so a crew started either way is the same version of the same agent.
"""

from __future__ import annotations

import functools
import inspect
import logging
import sys
from types import FunctionType
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

logger = logging.getLogger("decimalai.crewai")

_INSTRUMENTOR = "openinference.instrumentation.crewai"
#: On each method this module put in place, so that none is put in place twice.
_MARK = "_decimalai_one_run"


class _NotRun(BaseException):
    """Ends the instrumentor's wrapper where it would run the job. No ``except Exception`` stops it."""


class _Notes:
    """Stands in for the instrumentor's tracer and its span, and keeps what is written on them."""

    def __init__(self) -> None:
        self.name: Optional[str] = None
        self.attributes: Dict[str, Any] = {}

    def start_as_current_span(self, name: str, attributes: Any = None, **_: Any) -> "_Notes":
        self.name = name
        self.attributes.update(attributes or {})
        return self

    def __enter__(self) -> "_Notes":
        return self

    def __exit__(self, *_: Any) -> None:
        return None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_attributes(self, attributes: Any) -> None:
        self.attributes.update(attributes)

    def set_status(self, *_: Any, **__: Any) -> None:
        return None

    def record_exception(self, *_: Any, **__: Any) -> None:
        return None


def _layers(method: Any) -> Iterator[Any]:
    """A method, then what it wraps, inwards."""
    for _ in range(20):
        if method is None:
            return
        yield method
        method = getattr(method, "__wrapped__", None)


def _instrumented(method: Any) -> Tuple[Any, Any]:
    """``(the instrumentor's wrapper of this method, the method under it)``, or ``(None, None)``."""
    for layer in _layers(method):
        wrapper = getattr(layer, "_self_wrapper", None)
        if type(wrapper).__module__.startswith(_INSTRUMENTOR):
            return wrapper, layer.__wrapped__
    return None, None


def _step(cls: Any, twin: str, instance: Any, args: Any, kwargs: Any) -> Any:
    """``(tracer, name, attributes)`` of the step the instrumentor gives this job, or None."""
    try:
        wrapper, method = _instrumented(cls.__dict__.get(twin))
        if wrapper is None:
            return None

        @functools.wraps(method)
        def not_run(*_: Any, **__: Any) -> Any:
            raise _NotRun

        signature = inspect.signature(method)
        not_run.__signature__ = signature.replace(  # type: ignore[attr-defined]
            parameters=[p for n, p in signature.parameters.items() if n != "self"])
        notes = _Notes()
        try:
            type(wrapper)(tracer=notes)(not_run, instance, args, kwargs)
        except _NotRun:
            pass
        # No name: tracing is suppressed here, and the wrapper stood aside.
        return (wrapper._tracer, notes.name, notes.attributes) if notes.name else None
    except Exception:  # noqa: BLE001 - a job nobody could describe still runs
        logger.debug("CrewAI step not described (non-fatal)", exc_info=True)
        return None


def _end(span: Any, result: Any) -> None:
    try:
        from openinference.instrumentation import get_output_attributes
        from opentelemetry.trace import StatusCode

        span.set_status(StatusCode.OK)
        span.set_attributes(dict(get_output_attributes(result)))
    except Exception:  # noqa: BLE001 - the job is done; its answer is the caller's
        logger.debug("CrewAI answer not recorded (non-fatal)", exc_info=True)


def _fail(span: Any, error: BaseException) -> None:
    from opentelemetry.trace import Status, StatusCode

    span.set_status(Status(StatusCode.ERROR, str(error)))
    span.record_exception(error)


def _agent_running(cls: Any) -> Any:
    """The instrumentor's own "an agent's step is open" switch: CrewAI runs an agent as a Flow,
    and with the switch on the Flow gets no steps of its own."""
    wrapper, _ = _instrumented(cls.__dict__.get("kickoff"))
    return getattr(sys.modules.get(type(wrapper).__module__), "_agent_kickoff_active", None)


def _awaited(cls: Any, twin: str, original: Any) -> Optional[Callable[..., Any]]:
    """An async method, in the step its sync ``twin`` has. None once the instrumentor does this itself."""
    if _instrumented(original)[0] is not None:
        return None

    @functools.wraps(original)
    async def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        # With stream=True this only hands back a stream, which runs the job in a call of its own.
        asked = (args, kwargs)
        if cls.__name__ == "Agent":
            # akickoff() passes every argument on, and one it wasn't given is no part of the question.
            asked = (args[:1], {k: v for k, v in kwargs.items() if v is not None})
        step = None if twin == "kickoff" and _streams(self) else _step(cls, twin, self, *asked)
        if step is None:
            return await original(self, *args, **kwargs)
        tracer, name, attributes = step
        switch = _agent_running(cls) if cls.__name__ == "Agent" else None
        with tracer.start_as_current_span(
            name, attributes=attributes, record_exception=False, set_status_on_exception=False,
        ) as span:
            token = switch.set(True) if switch is not None else None
            try:
                result = await original(self, *args, **kwargs)
            except Exception as error:
                _fail(span, error)
                raise
            finally:
                if token is not None:
                    switch.reset(token)
            _end(span, result)
            return result

    return method


def _streams(crew: Any) -> bool:
    return type(crew).__name__ != "Agent" and bool(getattr(crew, "stream", False))


def _handed_back(only: Callable[[Any], bool], original: Any) -> Optional[Callable[..., Any]]:
    """A sync ``kickoff()`` without a step when it ``only`` hands back what will run the job."""
    _, plain = _instrumented(original)
    if plain is None:
        return None

    @functools.wraps(original)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        return (plain if only(self) else original).__get__(self, type(self))(*args, **kwargs)

    return method


def _patch(cls: Any, name: str, make: Callable[[Any], Optional[Callable[..., Any]]]) -> None:
    current = cls.__dict__.get(name)
    for layer in _layers(current):
        if type(layer) is not FunctionType:
            break  # the instrumentor's wrapper, which ours goes around
        if _MARK in layer.__dict__:
            return
    method = make(current) if current is not None else None
    if method is not None:
        method.__dict__[_MARK] = True
        setattr(cls, name, method)


def install() -> None:
    """Hold every CrewAI job together. Safe to call again; does nothing until the instrumentor is on."""
    from crewai import Agent, Crew, Task
    from crewai.agent import core

    in_a_loop = getattr(core, "is_inside_event_loop", None)
    _patch(Crew, "kickoff", lambda m: _handed_back(_streams, m))
    if callable(in_a_loop):
        # Inside an event loop it returns kickoff_async()'s coroutine.
        _patch(Agent, "kickoff", lambda m: _handed_back(lambda _: in_a_loop(), m))
    _patch(Crew, "akickoff", lambda m: _awaited(Crew, "kickoff", m))
    _patch(Task, "_aexecute_core", lambda m: _awaited(Task, "_execute_core", m))
    # Agent.akickoff() is an alias that calls this one.
    _patch(Agent, "kickoff_async", lambda m: _awaited(Agent, "kickoff", m))
