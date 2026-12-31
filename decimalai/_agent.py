"""`decimalai.agent_config()` — an agent's prompt and skills, read at run time.

An agent's prompt is typed in the dashboard and stored as a versioned object on
the platform, and its skills are assigned there. This is how a running process
gets both, for code that calls a model itself (a raw provider SDK, a hand-written
tool loop)::

    support = decimalai.agent_config("refund-bot", fallback=BASE_PROMPT)
    run = support.run(question, variables=customer)  # one user message
    run.system                                       # the prompt, then the skill list
    run.tool_spec                                    # the load_skill tool
    run.load_skill(name)                             # when the model calls it

A framework with its own adapter has its own ``agent_config()`` that returns the
same two things in that framework's shape: ``decimalai.openai_agents.agent_config``.
All of them share `decimalai._agent_binding.AgentBinding`.

EXPLICIT, NEVER AUTO-INJECTED
-----------------------------
The prompt comes back as data and the caller hands it to the model themselves.
Injecting it silently would mean their repo reads "Never issue refunds over
$500" while the model was handed "You are a helpful assistant", and nothing in
their own source would show it.

Explicit does NOT cost the no-redeploy property: the prompt is read at run time
and re-read in the background, so a dashboard edit reaches the next runs.

FAIL CLOSED
-----------
`SavedPrompt.system_prompt is None` means one thing only: the agent exists and
has no prompt set. It MUST NOT also be reachable from a 404, a timeout, a missing
key, or a response shape this SDK did not expect. An agent that silently runs
with no instructions at all is worse than one that refuses to start.

That is why `_from_payload` checks for the KEY and never reaches for
`payload.get("system_prompt")`: `.get()` turns every wrong-shaped 200 — an
older backend, a captive-portal login page, a proxy's error envelope — into a
plausible-looking empty prompt.

KEYLESS
-------
With no API key and no ``init()`` there is no workspace to read, which is a
mode, not an error (`decimalai._keyless`): the fallback is the prompt
(``keyless=True``, ``prompt_source == "fallback (no key)"``) and the skills are
the ones the project lists in ``.decimal/skills.toml``. Fail-closed still holds where it
matters: in a project ``.decimal/link.toml`` says is connected, no key raises.
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Dict, List, NoReturn, Optional, Set, Tuple
from uuid import uuid4

from ._agent_binding import AgentBinding, ConversationRecord

logger = logging.getLogger("decimalai")


@dataclass(frozen=True, repr=False)
class SavedPrompt:
    """What the platform knows about an agent's prompt, as of one read.

    A frozen dataclass, not a dict, for two reasons. Against a backend older
    than a field, `config.system_prompt` fails at the attribute — at startup,
    on the line that reads it — rather than as a `KeyError` deep inside a
    request handler days later. And frozen means a value read once at import
    cannot be mutated halfway through a process into something the traces no
    longer describe.

    Attributes:
        agent_name: The agent's CANONICAL name, as the server resolved it. Not
            necessarily the string that was passed: an agent renamed in the
            dashboard keeps answering to its old name (there is no
            server→client push, so deployed code goes on sending the old one),
            and `resolved_from` records that it happened.
        system_prompt: The effective prompt, or None when none is set. Never
            None for any other reason — see the module docstring.
        version_number: Which version `system_prompt` came from.
        content_hash: Its content hash. Pass it back as `if_none_match` to poll
            for edits cheaply; it is also the right thing to log next to a run.
        label: The optional note whoever saved that version left on it.
        version_mode: "latest" (track edits) or "pinned" (hold one version).
        pinned_version_number: The pinned version when pinned, else None.
        agent_id: The agent's platform id. None for an agent that predates the
            identity table and has never been written to since — which is why
            it is not the thing anything here keys on.
        resolved_from: The name that was ASKED for, when it differs from
            `agent_name` — i.e. this agent has been renamed. None normally.
    """

    agent_name: str
    system_prompt: Optional[str]
    version_number: Optional[int] = None
    content_hash: Optional[str] = None
    label: Optional[str] = None
    version_mode: str = "latest"
    pinned_version_number: Optional[int] = None
    agent_id: Optional[str] = None
    resolved_from: Optional[str] = None
    #: True when this config did NOT come from the platform on this call — it is
    #: either a cached value served because the platform was unreachable, or the
    #: caller's own `fallback=`. Log it. An agent silently running on a stale or
    #: substitute prompt is exactly the thing that must not be invisible.
    is_fallback: bool = False
    #: Set only when `is_fallback` — how old the served value is, in seconds,
    #: or None for a caller-supplied fallback that was never fetched.
    stale_age_seconds: Optional[float] = None
    #: True when no API key is set and ``init()`` was never called: the agent runs
    #: keyless (`decimalai._keyless`) on its fallback, and DecimalAI was not asked.
    keyless: bool = False
    #: True when this is the app's own copy of the last version DecimalAI served
    #: (``agent_config(..., last_known=...)``), used because DecimalAI could not be read.
    from_last_known: bool = False

    def __repr__(self) -> str:
        """Never dumps the prompt body — a prompt is up to 100,000 characters.

        The default dataclass repr would put all of it into every traceback,
        log line and `print(config)`. The distinction that actually matters at
        a glance — "is there a prompt, and which version is it?" — survives:
        `system_prompt=<412 chars>` and `system_prompt=None` do not look alike.
        """
        body = (
            "None" if self.system_prompt is None
            else f"<{len(self.system_prompt)} chars>"
        )
        return (
            f"SavedPrompt(agent_name={self.agent_name!r}, system_prompt={body}, "
            f"version_number={self.version_number!r}, "
            f"content_hash={self.content_hash!r})"
        )

    @classmethod
    def _from_payload(
        cls, payload: Any, *, requested_name: str
    ) -> "SavedPrompt":
        """Build from `GET /api/v1/agents/{name}/prompt`, or raise.

        The membership check on `system_prompt` is the load-bearing line of
        this module; the rest of the fields use `.get()` because a backend that
        stops sending `label` is a cosmetic gap, while one that stops sending
        the prompt is an agent about to run with no instructions.
        """
        if not isinstance(payload, dict) or "system_prompt" not in payload:
            raise ValueError(
                "Unexpected response reading the system prompt for "
                f"{requested_name!r}: no 'system_prompt' field. Refusing to "
                "treat this as 'no prompt set' — check that base_url points "
                "at a DecimalAI backend and that it is current. "
                f"Got: {_summarize(payload)}"
            )

        prompt = payload["system_prompt"]
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError(
                "Unexpected response reading the system prompt for "
                f"{requested_name!r}: 'system_prompt' is "
                f"{type(prompt).__name__}, not a string."
            )

        return cls(
            # `or requested_name`: canonicalization is a nicety (it makes a
            # renamed agent's config self-describing), so a backend that omits
            # the name degrades to the name the caller already holds rather
            # than failing the load.
            agent_name=str(payload.get("agent_name") or requested_name),
            system_prompt=prompt,
            version_number=payload.get("version_number"),
            content_hash=payload.get("content_hash"),
            label=payload.get("label"),
            version_mode=str(payload.get("version_mode") or "latest"),
            pinned_version_number=payload.get("pinned_version_number"),
            agent_id=payload.get("agent_id"),
            resolved_from=payload.get("resolved_from"),
        )


def _summarize(payload: Any) -> str:
    """A short, safe description of a response we could not read.

    Keys for a dict (never values — one of them could be a secret), and a
    clipped repr for anything else. The point is to tell an HTML login page
    apart from an old backend without pasting either into a log.
    """
    if isinstance(payload, dict):
        keys = sorted(str(k) for k in payload)[:8]
        return ("a JSON object with keys " + ", ".join(keys)) if keys else "{}"
    text = repr(payload)
    return text[:120] + "…" if len(text) > 120 else text


#: `(name_sent, canonical_name)` pairs already warned about, so a rename is
#: reported once per process rather than on every `agent_config()` call. Same
#: shape as `_warn_on_near_miss_agent_name` in `__init__.py`: a warning that
#: repeats is a warning people filter out.
_WARNED_RENAMES: Set[Tuple[str, str]] = set()


def _warn_if_renamed(config: SavedPrompt) -> None:
    """Say so when the server canonicalized the name — traces do NOT follow.

    A rename is handled asymmetrically on the server, and the halves are easy
    to mistake for each other. `canonical_agent_name` is called from the agents
    router and from the skill resolver, so the PROMPT and the SKILLS follow a
    rename. It is called from nowhere in the trace ingest path, so traces keep
    landing under whatever string `instrument(agent_name=...)` was given.

    The result is an agent that looks entirely healthy and is quietly split in
    two: the dashboard page for the new name shows the prompt and the skills,
    and the runs show up on the old one. Nothing errors. So the one place that
    can see both names says it, once, and names the exact edit that fixes it.

    Deliberately does NOT rewrite anything. The name bound at `instrument()` is
    the caller's, and silently re-pointing their traces mid-process is the
    class of behaviour this whole module exists to avoid.
    """
    if not config.resolved_from:
        return
    key = (config.resolved_from, config.agent_name)
    if key in _WARNED_RENAMES:
        return
    _WARNED_RENAMES.add(key)
    logger.warning(
        "decimalai: agent %r was renamed to %r. Its prompt and "
        "skills still resolve under the old name, but trace ingest does NOT "
        "follow a rename — your instrument(agent_name=%r) is still filing "
        "traces under the old name. Update it to %r.",
        config.resolved_from, config.agent_name,
        config.resolved_from, config.agent_name,
    )


#: agent_name -> (config, fetched_at_monotonic). Process-local; a cached entry is
#: served only while it is younger than `cache_ttl_seconds`, or — regardless of
#: age — when the platform cannot be reached at all. See agent_config().
_prompt_cache: Dict[str, "tuple[SavedPrompt, float]"] = {}
_prompt_cache_lock = Lock()

#: Default: DO NOT serve a cached prompt in place of a live read.
#:
#: The cache exists for one job — surviving an outage — so by default it is only
#: consulted when the platform cannot be reached. Serving a fresh read from cache
#: would quietly cost the property Phase 3c exists for (edit the prompt in the
#: dashboard, the next run picks it up) and would blunt fail-closed: a revoked key
#: or a deleted agent would keep "working" until the TTL expired.
#: `agent_config()` is documented as a once-per-process call, so there is nothing to
#: optimise here. A caller who really does read per run can opt in.
_DEFAULT_PROMPT_CACHE_TTL_S = 0.0


def _reset_prompt_cache() -> None:
    """Drop every cached prompt.

    Called by `init()`. Re-initialising points the SDK at a different key,
    workspace or base_url, and serving the previous one's prompt for the same
    agent name would be a cross-workspace read. Also what test suites use to
    keep the process-local cache from leaking between cases.
    """
    with _prompt_cache_lock:
        _prompt_cache.clear()


def read_prompt(
    agent_name: str,
    *,
    version: Optional[int] = None,
    fallback: Optional[str] = None,
    cache_ttl_seconds: float = _DEFAULT_PROMPT_CACHE_TTL_S,
    last_known: Optional[Dict[str, Any]] = None,
) -> SavedPrompt:
    """Read an agent's saved prompt from DecimalAI: one HTTP request.

    The read every ``agent_config()`` starts with and re-runs to refresh its copy.

    Args:
        agent_name: The agent as it exists on DecimalAI. A renamed agent still
            answers to its old name — `agent_name` comes back canonical, and a
            one-time warning says so.
        version: Read one historical version instead of the effective one.
        fallback: A prompt to use if the platform cannot be reached AND nothing
            is cached. The result then carries `is_fallback=True`.
        cache_ttl_seconds: Serve a previously-fetched prompt without re-asking.
            Default 0. Regardless of it, the last good value IS served when the
            platform is unreachable: stale beats down.
        last_known: The app's own copy of the agent (``support.snapshot()``, checked
            by ``decimalai._last_known.check``). Its prompt is served when DecimalAI is
            unreachable and this process has no copy of its own, ahead of
            ``fallback``; and in place of ``fallback`` when no key is set or DecimalAI
            is switched off. The result then carries ``from_last_known=True``.

    With no API key set and ``decimalai.init()`` never called, DecimalAI is not
    asked: the result is the fallback (or no prompt), with ``keyless=True``.

    Raises:
        AgentNotFoundError: no such agent in this workspace.
        ValueError: `agent_name` is empty, or the response was not a prompt
            payload this SDK can read.
        DecimalAPIError: any other HTTP failure (bad key, unresolvable pin).
    """
    if not str(agent_name or "").strip():
        raise ValueError(
            "agent_config() needs the agent's name, e.g. "
            'decimalai.agent_config("refund-bot").'
        )

    from ._config import _disabled_by_init, _get_client, _keyless

    if _disabled_by_init():
        # The kill switch: DecimalAI is not asked, and the agent runs on its
        # fallback text (or says it cannot run without one).
        if last_known is not None:
            from ._last_known import prompt_of

            return prompt_of(last_known, keyless=False)
        if fallback is None:
            raise RuntimeError(
                f"DecimalAI is switched off (decimalai.init(enabled=False)), so the prompt of "
                f"{agent_name!r} cannot be read; pass agent_config(..., fallback=...) to run without it."
            )
        return SavedPrompt(agent_name=agent_name, system_prompt=fallback, is_fallback=True)
    if _keyless():
        # No key anywhere: there is no workspace to read from. The fallback is the
        # prompt, and no fallback means the instructions are the skill list alone.
        if last_known is not None:
            from ._last_known import prompt_of

            return prompt_of(last_known, keyless=True)
        return SavedPrompt(agent_name=str(agent_name), system_prompt=fallback,
                           is_fallback=True, keyless=True)

    key = f"{agent_name}\x00{version if version is not None else ''}"

    # A fresh cached value short-circuits the network entirely.
    if cache_ttl_seconds > 0:
        with _prompt_cache_lock:
            entry = _prompt_cache.get(key)
        if entry is not None:
            cached, fetched_at = entry
            if time.monotonic() - fetched_at < cache_ttl_seconds:
                return cached

    client = _get_client()
    with _prompt_cache_lock:
        have_copy = key in _prompt_cache
    try:
        if have_copy or last_known is not None or fallback is not None:
            # There is something to run on, so the program doesn't stand still for this.
            from ._client import _PROGRAM_WAIT_S, _answer_within

            with _answer_within(_PROGRAM_WAIT_S):
                payload = client.get_agent_prompt(agent_name, version=version)
        else:
            payload = client.get_agent_prompt(agent_name, version=version)
    except Exception as exc:
        # Only availability failures may be softened. A 404 (no such agent) or a
        # 409 (unresolvable pin) is a real answer from a reachable platform and
        # must still raise — serving a stale prompt for a deleted agent would be
        # worse than stopping.
        if not _is_availability_failure(exc):
            raise
        stand_in = _stand_in(client, agent_name, exc, key=key, fallback=fallback, last_known=last_known)
        if stand_in is None:
            raise
        return stand_in

    # `get_agent_prompt` only returns None for a 304, which needs a conditional
    # request this call never makes.
    config = SavedPrompt._from_payload(payload, requested_name=str(agent_name))
    _warn_if_renamed(config)
    with _prompt_cache_lock:
        _prompt_cache[key] = (config, time.monotonic())
    return config


def _stand_in(client: Any, agent_name: str, exc: BaseException, *, key: str, fallback: Optional[str],
              last_known: Optional[Dict[str, Any]]) -> Optional[SavedPrompt]:
    """What the agent runs on while DecimalAI can't be read, best first: this process's own copy,
    the app's last known version, the code's fallback. None when there is none of them."""
    import httpx

    if isinstance(exc, httpx.TimeoutException) and isinstance(getattr(client, "base_url", None), str):
        # This read waited out its limit. The first run, seconds later, doesn't wait for its skills too.
        from . import skill_router

        skill_router._hot_path_breakers.for_host(client.base_url).open_now(exc)
    with _prompt_cache_lock:
        entry = _prompt_cache.get(key)
    if entry is not None:
        cached, fetched_at = entry
        age = time.monotonic() - fetched_at
        logger.warning(
            "decimalai: platform unreachable reading the prompt of %r (%s) — serving the "
            "cached copy, %.0fs old.",
            agent_name, exc, age,
        )
        return replace(cached, is_fallback=True, stale_age_seconds=age)
    if last_known is not None:
        from ._last_known import prompt_of

        logger.warning(
            "decimalai: platform unreachable reading the prompt of %r (%s) and nothing "
            "cached — running on the last known version (taken %s).",
            agent_name, exc, last_known.get("taken_at"),
        )
        return prompt_of(last_known, keyless=False)
    if fallback is not None:
        logger.warning(
            "decimalai: platform unreachable reading the prompt of %r (%s) and nothing "
            "cached — using the fallback prompt.",
            agent_name, exc,
        )
        return SavedPrompt(agent_name=str(agent_name), system_prompt=fallback, is_fallback=True)
    return None


def _is_availability_failure(exc: BaseException) -> bool:
    """Whether this failure means "could not reach the platform" rather than
    "the platform answered, and the answer was no"."""
    import httpx

    from ._client import DecimalRateLimitError

    # A 429 is a server without room for the request, which used to be waited out for up to 30 s.
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, DecimalRateLimitError)):
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    # 520 to 530 are the edge's own, for a server it can't reach (521 is "the server is down").
    return status in (500, 502, 503, 504) or (isinstance(status, int) and 520 <= status <= 530)


# ── what decimalai.agent_config() returns ──────────────────────────────────────

#: The run whose ``load_skill`` call is being served in this context. `Run.load_skill`
#: sets it for the length of one load, so the load is served against that run's own
#: routing decision, from whichever thread or task the caller is on.
_RUN: "ContextVar[Optional[str]]" = ContextVar("decimalai_agent_run", default=None)

#: The SkillRouter behind every agent config. `init()` drops it (see
#: `_drop_adapter_skill_routers`) when a re-init changes the key or workspace.
_skill_router_singleton: Any = None


def _get_skill_router() -> Any:
    """The SkillRouter for `AgentConfig`, built on first use; None when switched off."""
    global _skill_router_singleton
    from ._config import _disabled_by_init

    if _disabled_by_init():
        return None
    if _skill_router_singleton is not None:
        return _skill_router_singleton
    try:
        from ._config import _get_config
        from .skill_router import SkillRouter

        config = _get_config()
        _skill_router_singleton = SkillRouter(
            api_key=config.api_key, base_url=config.base_url,
            # Every routing call names its agent; no router default.
            agent_name=None,
            # Skill text reaches the model through load_skill, not the prompt.
            inject_body=False,
        )
        return _skill_router_singleton
    except Exception:
        logger.debug("SkillRouter init failed", exc_info=True)
        return None


def _ensure_initialized() -> None:
    """`decimalai.init()` from the environment when nothing initialized the SDK yet.

    Not without a key: that is keyless mode (`decimalai._keyless`), not an error.
    """
    from . import _config

    # Not `_client is None`: `init(enabled=False)` leaves no client too, and
    # initializing again from the environment would turn the kill switch back off.
    if _config._config is None and _config._client is None and not _config._keyless():
        import decimalai

        decimalai.init()


def _open_prompt(agent_name: str, fallback: Optional[str],
                 last_known: Optional[Dict[str, Any]] = None) -> SavedPrompt:
    """What every ``agent_config()`` starts with: the prompt it runs on, keyed or keyless.

    Keyless (no key, no ``init()``): refuses in a project ``.decimal/link.toml``
    says is connected, else says once that the agent runs keyless. With a key: an
    agent the workspace does not have is created rather than refused (with no ``fallback``,
    one line says it has no prompt: the name may be misspelt), and the
    project is connected for it on its first keyed run (`decimalai._keyless.connect`).

    ``last_known`` (checked): with no key, the agent runs on that copy instead, in a
    connected project too, since what the guard there prevents is an agent quietly
    running without its prompt and skills. With a key, it stands in for DecimalAI
    when DecimalAI can't be reached (`read_prompt`).
    """
    from . import _config, _run_line
    from . import _keyless as keyless
    from ._client import AgentNotFoundError
    from ._config import _disabled_by_init, _keyless

    # Only with a copy: a read without one is the call it always was.
    copy_kwargs: Dict[str, Any] = {"last_known": last_known} if last_known is not None else {}
    if _keyless():
        prompt = read_prompt(agent_name, fallback=fallback, **copy_kwargs)
        if last_known is not None:
            logger.warning(
                "decimalai: no API key is set, so agent %r runs on its last known version from "
                "DecimalAI (taken %s). Nothing is sent.", prompt.agent_name, last_known.get("taken_at"))
            return prompt
        keyless.check_link(prompt.agent_name)
        keyless.announce(prompt.agent_name)
        return prompt
    _ensure_initialized()
    _run_line.learn_workspace(_config._client)
    created = False
    try:
        prompt = read_prompt(agent_name, fallback=fallback, **copy_kwargs)
    except AgentNotFoundError:
        # An agent exists once it is used (traces or manifests make one on the
        # platform), so a name the workspace has not seen is a new agent, not a typo
        # to refuse. Created without a prompt: the code's own prompt is not saved.
        try:
            created = keyless.create_agent(str(agent_name))
        except Exception as exc:
            if fallback is None or not _is_availability_failure(exc):
                raise
            logger.warning(
                "decimalai: could not create agent %r on DecimalAI (%s), so this run uses the fallback "
                "prompt. The next start tries again.", agent_name, exc)
            return SavedPrompt(agent_name=str(agent_name), system_prompt=fallback, is_fallback=True)
        prompt = read_prompt(agent_name, fallback=fallback, **copy_kwargs)
    told = (not _disabled_by_init() and not prompt.is_fallback
            and keyless.connect(prompt.agent_name, router=_get_skill_router, created=created))
    if created and fallback is None and prompt.system_prompt is None:
        keyless.say_no_prompt(prompt.agent_name)
    elif created and not told:
        keyless.say_created(prompt.agent_name)
    return prompt


#: The span attributes a prompt record becomes (see `_prompt_attributes`).
_PROMPT_ATTRIBUTES = (
    ("decimal.agent", "decimal_agent"),
    ("decimal.prompt.source", "source"),
    ("decimal.prompt.version", "version"),
    ("decimal.prompt.content_hash", "content_hash"),
    ("decimal.prompt.variables", "variables"),
)


def _prompt_attributes(record: Dict[str, Any]) -> Dict[str, Any]:
    """A run's prompt record as OpenTelemetry span attributes (names, never values)."""
    attributes: Dict[str, Any] = {}
    for attribute, key in _PROMPT_ATTRIBUTES:
        value = record.get(key)
        if value is None:
            continue
        attributes[attribute] = list(value) if isinstance(value, (list, tuple)) else value
    if record.get("skills_unavailable"):
        attributes["decimal.skills.unavailable"] = record["skills_unavailable"]
    return attributes


def _annotate_current_span(attributes: Dict[str, Any]) -> None:
    """Set attributes on the OpenTelemetry span that is current, if one is recording."""
    try:
        from opentelemetry import trace as trace_api
    except ImportError:
        return
    try:
        span = trace_api.get_current_span()
        if span is None or not span.is_recording():
            return
        for key, value in attributes.items():
            span.set_attribute(key, value)
    except Exception:  # a record must never break a run
        logger.debug("could not annotate the current span", exc_info=True)


def _record_turn(fields: Dict[str, Any]) -> bool:
    """A composed run's record onto the OpenTelemetry run live now (False: none is).

    The routing decision and the names offered and delivered go on the run's skill
    rail; the prompt record (version, hash, variable names) on the current span.
    """
    from .otel import record_skill_rail

    if isinstance(fields.get("prompt"), dict):
        _annotate_current_span(_prompt_attributes(fields["prompt"]))
    return record_skill_rail(
        routing_id=fields.get("routing_id"),
        offered=fields.get("offered"),
        delivered=fields.get("delivered"),
        delivered_versions=fields.get("delivered_versions"),
        prompt_text=fields.get("system_prompt"),
    )


def _serve_and_record(
    router: Any, name: str, *, scope: Optional[str], agent_name: str, record: Any = None,
) -> str:
    """One skill's text for the model; a served body is recorded on the live run.

    ``record`` takes the load (``loaded``, ``loaded_hashes``, ``delivered_versions``)
    for a framework whose trace is not built from OpenTelemetry spans; by default it
    goes on the OpenTelemetry run live now.
    """
    if router is None:
        return "load_skill error: skill router unavailable."
    try:
        body = router.load_skill(name, scope=scope, agent_name=agent_name)
    except Exception:
        logger.debug("load_skill failed (non-fatal)", exc_info=True)
        return f"load_skill error: could not load {name!r} (transient error)."
    if scope is not None:
        # Only names whose body was actually served reach the record.
        try:
            served = router.consume_loaded_names(scope=scope)
            hashes = router.consume_loaded_hashes(scope=scope) or {}
            versions = router.consume_delivered_versions(scope=scope)
            if served:
                if record is None:
                    from .otel import record_skill_rail as record
                record(loaded=served, loaded_hashes=hashes, delivered_versions=versions)
        except Exception:
            logger.debug("load_skill record failed (non-fatal)", exc_info=True)
    return body


#: What moved from the config onto a run in decimalai 0.21, and where it went.
_MOVED_TO_RUN = {
    "system": "support.system(message, context=...) is support.run(message, variables=...).system",
    "tool_spec": "support.tool_spec is run.tool_spec, on the run support.run(message, variables=...) returns",
    "load_skill": "support.load_skill(name) is run.load_skill(name), on the run the model's call belongs to",
}


class Run:
    """One user message to an agent, from the question to the final answer.

    Made by :meth:`AgentConfig.run`, which has routed the message and filled the
    prompt by the time it returns. Give :attr:`system` and :attr:`tool_spec` to this
    message's model calls, and answer each ``load_skill`` call they make with
    :meth:`load_skill`, from any thread or task.
    """

    def __init__(self, config: "AgentConfig", key: str, system: str,
                 tool_names: List[str], shown: List[str], trace_id: Optional[str] = None,
                 named: bool = False) -> None:
        self._config = config
        self._key = key
        self._system = system
        self._tool_names = tool_names
        self._shown = shown
        self._trace_id = trace_id
        self._named = named

    def __repr__(self) -> str:
        return f"Run(agent={self._config.name!r}, skills={self._shown!r})"

    @property
    def system(self) -> str:
        """The system text: the prompt with its ``{{variables}}`` filled, then the skill list.

        The skill list ends with one sentence naming the ``load_skill`` tool. In a run
        that named its skills (``support.run(skills=[...])``), the named skills' full
        text follows the prompt instead, and nothing names a tool.
        """
        return self._system

    @property
    def trace_id(self) -> Optional[str]:
        """The DecimalAI trace an evaluation run is sent as (``prompt_version=`` or
        ``exclude_skills=`` on :meth:`AgentConfig.run`), when it runs inside an OpenTelemetry
        run (``decimalai.providers.agent_run()``); None otherwise."""
        return self._trace_id

    @property
    def tool_spec(self) -> Optional[Dict[str, Any]]:
        """The ``load_skill`` tool as ``{name, description, parameters}`` (JSON Schema).

        Translate it to your provider's tool type. Its ``name`` argument is an enum
        of the skills on this run's list when the agent's whole list fits. When the
        list was cut to fit it takes any name: the platform serves a skill of the
        agent's that the cap left off.

        None for a run that named its skills (``support.run(skills=[...])``): their
        text is already in :attr:`system`, and the model is given no tool to pick others.
        """
        from .skill_router import LOAD_SKILL_TOOL_DESCRIPTION, LOAD_SKILL_TOOL_NAME

        if self._named:
            return None
        return {
            "name": LOAD_SKILL_TOOL_NAME,
            "description": LOAD_SKILL_TOOL_DESCRIPTION,
            "parameters": self._config._tool_schema(self._tool_names),
        }

    def load_skill(self, name: str) -> str:
        """One listed skill's full text, for the model's ``load_skill`` call in this run.

        Always returns text the model can act on: a skill already loaded in this
        run, an unknown name or an outage come back as a sentence.
        """
        if self._named:
            return ("load_skill: this run's skills were chosen for it and are already in its "
                    "instructions. Follow those; no other skill can be loaded.")
        token = _RUN.set(self._key)
        try:
            return self._config._load_sync(str(name or "").strip())
        finally:
            _RUN.reset(token)


class AgentConfig(AgentBinding):
    """One agent's prompt and skills from DecimalAI, for code that calls a model itself.

    Made by :func:`agent_config`. Start a run for each user message::

        support = decimalai.agent_config("support", fallback=BASE_PROMPT)
        run = support.run(question, variables=customer)
        response = client.chat.completions.create(   # OpenAI's shape: {"type": "function", ...}
            model=MODEL, messages=[{"role": "system", "content": run.system}, *messages],
            tools=[*my_tools, {"type": "function", "function": run.tool_spec}])
        # when the model calls load_skill:
        text = run.load_skill(arguments["name"])

    `run()` routes the message (the first run before it returns, later ones in the
    background unless the agent's list is cut to fit) and fills the prompt's
    ``{{variables}}``. With an OpenTelemetry run live (``decimalai.init(openai=True)``,
    ``decimalai.providers.agent_run()``), the run's record goes on that run's trace.

    On the Anthropic Messages API use :func:`decimalai.anthropic.agent_config`
    instead. Anthropic reads a tool's schema from ``input_schema`` and rejects
    ``tool_spec``'s ``parameters``; that module's runs hand over the tool in
    Anthropic's shape and keep a chat's ``system`` the same for every message.

    Attributes:
        name: The agent's canonical DecimalAI name.
    """

    _VALUES_HINT = "Pass them as support.run(..., variables=...), as attributes or dict keys."

    def __init__(self, prompt: Any, *, fallback: Optional[str], on_unavailable: str,
                 last_known: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(prompt, fallback=fallback, on_unavailable=on_unavailable, last_known=last_known)

    def __repr__(self) -> str:
        return (
            f"AgentConfig(name={self.name!r}, prompt_version={self.prompt_version!r}, "
            f"skills={self.skill_names!r})"
        )

    def snapshot(self) -> Dict[str, Any]:
        """The agent as DecimalAI serves it now, for ``agent_config(..., last_known=...)``.

        ::

            support = decimalai.agent_config("reader", last_known=load_saved())
            if support.prompt_source == "decimalai":
                save(support.snapshot())      # JSON-ready: your database, a file

        Reads the prompt, the skill list and the full text of every listed skill (and of
        every skill a run of this config named) from DecimalAI, at the versions pinned
        on the agent: a prompt read, a list read and one read per skill. Store it where
        your app keeps things; a config given it back runs on it whenever it can't read
        the agent from DecimalAI.

        Raises:
            RuntimeError: no key is set, DecimalAI is switched off, or DecimalAI could
                not serve some part. A copy is only taken from DecimalAI itself, whole.
        """
        return self._take_snapshot()

    def __getattr__(self, name: str) -> Any:
        # Reached only when normal lookup fails: a name that moved onto a run says where.
        if name in _MOVED_TO_RUN:
            raise AttributeError(f"{_MOVED_TO_RUN[name]} (decimalai 0.21).")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # ── the pieces ───────────────────────────────────────────
    @property
    def prompt(self) -> Optional[str]:
        """The saved prompt as written (variables unfilled), else the fallback."""
        with self._lock:
            text = getattr(self._prompt, "system_prompt", None)
        return text if text is not None else self._fallback

    def run(self, message: Optional[str] = None, *, variables: Any = None,
            prompt_version: Optional[int] = None, exclude_skills: Optional[List[str]] = None,
            skills: Optional[List[str]] = None) -> Run:
        """Start a run for one user message: route it and compose its system text.

        Args:
            message: The user's message, which the skills are routed on. Without
                one, the skills come in the platform's fixed order.
            variables: Values for the prompt's ``{{variables}}``, as attributes or
                dict keys (``{{customer.name}}`` reads ``variables.customer.name``
                or ``variables["customer"]["name"]``).
            prompt_version: Run on this saved version of the prompt instead of the
                served one. Makes the run an evaluation run: kept out of the
                agent's numbers, and :attr:`Run.trace_id` names its trace.
            exclude_skills: Leave these skills off the run's list; its
                ``load_skill`` refuses them too. Also an evaluation run.
            skills: Pick this run's skills in code instead: their full text, at the
                version pinned on the agent, follows the prompt in :attr:`Run.system`.
                The run is not routed, so ``message`` is sent nowhere, and it gets no
                ``load_skill`` tool (:attr:`Run.tool_spec` is None). ``[]`` is a run
                with no skills. A skill DecimalAI can't serve now leaves the run
                without it, and the record says so (``on_unavailable="fail"``: raises).

        Raises:
            MissingPromptVariable: the prompt needs a value ``variables`` lacks.
            RuntimeError: ``on_unavailable="fail"`` and DecimalAI never returned
                this agent's skills.
            ValueError: ``prompt_version`` is not a version number, a skill name is
                empty, ``skills`` names a skill DecimalAI has none by, or ``skills`` is
                given with ``prompt_version`` or ``exclude_skills``.
            decimalai.EvaluationNotApplied: DecimalAI could not give the run that
                setup (an unknown version or skill, no API key, an older backend, an
                outage); the run is not started on the served setup instead.
        """
        from ._agent_binding import named_skill_list

        named = named_skill_list(skills)
        if named is not None:
            if prompt_version is not None or exclude_skills:
                raise ValueError("skills= picks a run's skills in code; it can't be combined with "
                                 "prompt_version= or exclude_skills=")
            return self._start(message, variables, None, named=named)
        if prompt_version is None and not exclude_skills:
            return self._start(message, variables, None)
        from . import _evaluation

        trial = _evaluation.Trial(_evaluation.Override.make(self.name, prompt_version, exclude_skills))
        with _evaluation.block(trial):
            return self._start(message, variables, None, trial)

    def conversation(self, *, variables: Any = None, state: Optional[Dict[str, Any]] = None) -> "Conversation":
        """One chat whose system text and ``load_skill`` stay the same for every message.

        ::

            chat = support.conversation(variables=customer)   # or conversation(state=saved)
            run = chat.run(question)                         # run.system: the same text every message
            tools = [*my_tools, run.tool_spec]               # the same definition every message
            saved = chat.state                               # store it beside the history

        Claude rejects a conversation whose system prompt or tool definitions
        changed once a thinking block is in its history (HTTP 400, "bound to a
        different conversation"). A conversation keeps what its first run was
        shown, so a newer saved prompt or skill list reaches the next one.

        Args:
            variables: Values for the prompt's ``{{variables}}``, for every run.
            state: An earlier conversation's :attr:`Conversation.state`, to
                continue it here (another process included).

        Raises:
            ValueError: ``state`` is not this agent's, or both arguments were given.
        """
        if state is not None:
            if variables is not None:
                raise ValueError("a resumed conversation keeps its first run's variables: "
                                 "pass state= or variables=, not both")
            if not isinstance(state, dict) or not isinstance(state.get("id"), str) \
                    or ConversationRecord.from_state(state.get("conversation"), self.name) is None:
                raise ValueError(f"state= takes a Conversation.state of agent {self.name!r} "
                                 "from this version of decimalai")
        return Conversation(self, variables, state)

    def _start(self, message: Optional[str], variables: Any, chat: Optional["Conversation"],
               trial: Any = None, named: Optional[List[str]] = None) -> Run:
        """One run: routed, composed (or the conversation's, reused), and its tool names."""
        key = f"run_{uuid4().hex}"
        context = {"message": message, "values": variables, "conversation": chat, "skills": named}
        state = self._prepare_run_sync(context, None, key)
        if state["text"] is None:
            state["text"] = self._compose(context, None, key, state)
        return Run(self, key, state["text"], list(state.get("tool_names") or []), list(state["names"]),
                   trace_id=trial.trace_id if trial is not None else None,
                   named=bool(state.get("named")))

    # ── the seams AgentBinding asks for ─────────────────────
    def _router(self) -> Any:
        return _get_skill_router()

    def _run_key(self) -> Optional[str]:
        return _RUN.get()

    def _message(self, context: Any, agent: Any) -> Optional[str]:
        message = context.get("message")
        return message.strip() or None if isinstance(message, str) else None

    def _named_skills(self, context: Any) -> Optional[List[str]]:
        named = context.get("skills")
        return list(named) if named is not None else None

    def _values(self, context: Any) -> Any:
        return context.get("values")

    def _agent_label(self, agent: Any) -> Optional[str]:
        return None

    def _record(self, **fields: Any) -> bool:
        return _record_turn(fields)

    def _note_evaluation(self, run_key: Optional[str], trial: Any) -> None:
        # The OpenTelemetry run live now (if any) is sent as an evaluation run, under an id the
        # run can name before the trace is assembled.
        from .otel import mark_evaluation_run

        trace_id = str(uuid4())
        if mark_evaluation_run(trace_id):
            trial._note(trace_id)

    def _serve_load(self, name: str) -> str:
        return _serve_and_record(self._router(), name, scope=self._run_key(), agent_name=self.name)

    def _conversation(self, context: Any, agent: Any) -> Optional[ConversationRecord]:
        chat = context.get("conversation")
        return chat._current() if chat is not None else None

    def _keep_conversation(self, context: Any, agent: Any, run_key: Optional[str],
                           record: ConversationRecord) -> None:
        chat = context.get("conversation")
        if chat is not None:
            chat._fix(record)


class Conversation:
    """One chat of an :class:`AgentConfig`: its system text and tool, fixed at its first run.

    Made by :meth:`AgentConfig.conversation`. Each message is a :meth:`run`, still
    routed on its own message for the record; the text and tool the model sees do
    not move. Everything else in ``system`` and ``tools`` has to stay the same too,
    your own parts included: facts that change per message belong in the user message.

    Attributes:
        id: This conversation's id.
    """

    def __init__(self, config: AgentConfig, variables: Any, state: Optional[Dict[str, Any]]) -> None:
        self._config = config
        self._variables = variables
        self._lock = Lock()
        self._record: Optional[ConversationRecord] = (
            ConversationRecord.from_state(state["conversation"], config.name) if state else None)
        self.id: str = state["id"] if state else uuid4().hex

    def __repr__(self) -> str:
        return f"Conversation(agent={self._config.name!r}, id={self.id!r})"

    def run(self, message: Optional[str] = None) -> Run:
        """One user message of this conversation.

        The first run composes the system text (the prompt filled from ``variables``,
        then the skill list routed on ``message``) and the ``load_skill`` definition;
        later runs reuse both and route their message in the background, for the record.
        """
        return self._config._start(message, self._variables, self)

    @property
    def state(self) -> Optional[Dict[str, Any]]:
        """The conversation as JSON-ready data; None before its first run.

        Pass it to ``support.conversation(state=...)`` to continue the
        conversation in another process with the same system text and tool.
        """
        record = self._current()
        if record is None:
            return None
        return {"id": self.id, "conversation": record.to_state(self._config.name)}

    def _fix(self, record: ConversationRecord) -> None:
        with self._lock:
            if self._record is None:
                self._record = record

    def _current(self) -> Optional[ConversationRecord]:
        with self._lock:
            return self._record


def agent_config(
    agent_name: str,
    *,
    fallback: Optional[str] = None,
    on_unavailable: str = "continue",
    last_known: Optional[Dict[str, Any]] = None,
) -> AgentConfig:
    """An agent's prompt and skills from DecimalAI, for code that calls a model itself.

    ::

        import decimalai

        support = decimalai.agent_config("support", fallback=BASE_PROMPT)
        run = support.run(question, variables=customer)
        # system=run.system, tools=[*my_tools, run.tool_spec]
        # ... when the model calls load_skill(name): run.load_skill(name)

    Reads the agent's saved prompt here and keeps a local copy, re-read in the
    background at most once a minute. Each `AgentConfig.run()` routes its
    message: the first run before it returns, later ones in the background, and
    every run of an agent with more skills than fit the list. Initializes the SDK
    from ``DECIMAL_API_KEY`` when ``decimalai.init()`` has not been called; an
    agent the workspace has no agent by is created (without a prompt). The first
    keyed run in a git checkout copies the project's skills (``.decimal/skills.toml``)
    onto the agent once and writes ``.decimal/link.toml``. From then on the agent's
    skills live on DecimalAI: the dashboard and ``decimalai skills add`` change them.

    With no key and no ``init()``, the agent runs keyless: the ``fallback`` is its
    prompt and each run lists the skills ``.decimal/skills.toml`` lists (registry
    skills ``decimalai skills add`` installed, and skills you wrote), read from disk.
    Nothing is sent. In a project with ``.decimal/link.toml``, no key raises instead.

    A framework with its own adapter has its own ``agent_config()``, which hands
    the same prompt and skills over in that framework's shape:
    ``decimalai.openai_agents.agent_config``, ``decimalai.pydantic_ai.agent_config``,
    ``decimalai.adk.agent_config`` and ``decimalai.anthropic.agent_config``.

    Args:
        agent_name: The agent's name in DecimalAI.
        fallback: The prompt to use when the agent has no saved prompt, when
            DecimalAI cannot be reached now, or when no key is set. With a key
            and without one, an unreachable DecimalAI raises here rather than
            starting an agent with no prompt.
        on_unavailable: ``"continue"`` (default) composes runs without skills
            when DecimalAI never returned them, and the record says so;
            ``"fail"`` raises from `AgentConfig.run()` instead.
        last_known: What :meth:`AgentConfig.snapshot` returned, kept by your app.
            When the config can't read the agent from DecimalAI (unreachable as it
            starts, or no key set, in a connected project too), it runs on this
            copy: its prompt, skill list and skill text, with ``prompt_source``
            ``"decimalai (last known)"``, and with a key goes back to DecimalAI once
            a background read succeeds. A skill a run names that DecimalAI can't
            serve at that moment comes from it too. A key DecimalAI rejects still
            raises. An agent DecimalAI no longer has doesn't use this copy either:
            it is created again without a prompt and runs on ``fallback``.

    Raises:
        DecimalConfigError: no key is set in a project ``.decimal/link.toml``
            connects to a workspace, and there is no ``last_known``.
        ValueError: ``on_unavailable`` is neither ``"continue"`` nor ``"fail"``, or
            ``last_known`` is not a snapshot of this agent.
    """
    if on_unavailable not in ("continue", "fail"):
        raise ValueError("on_unavailable must be 'continue' or 'fail'")
    snapshot = None
    if last_known is not None:
        from ._last_known import check

        snapshot = check(last_known, agent_name)
    prompt = _open_prompt(agent_name, fallback, snapshot)
    return AgentConfig(prompt, fallback=fallback, on_unavailable=on_unavailable, last_known=snapshot)


def load_agent(*args: Any, **kwargs: Any) -> NoReturn:
    """Renamed in decimalai 0.21: :func:`agent_config`."""
    raise TypeError(
        "decimalai.load_agent() was renamed decimalai.agent_config() in decimalai 0.21; "
        "it takes the same arguments. Each user message is now a run: "
        "run = support.run(message, variables=...), then run.system, run.tool_spec "
        "and run.load_skill(name)."
    )
