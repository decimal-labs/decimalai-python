"""The conformance contract — one spec, every framework.

This file is the specification. Every assertion the suite makes lives here, and
nowhere else. Drivers run their framework's documented snippet; these functions
grade the result. A framework does not get its own assertions, ever: if an item
seems wrong for one adapter, either the contract is wrong (fix it here, for
everybody) or the adapter is wrong (which is a finding, not a test bug).

Each item is one function taking the :class:`~tests.conformance.harness.Observation`
— the payloads captured ON THE WIRE by the probe, plus what the driver was asked
to produce — and returning a :class:`Result` with a precise message. Nothing
reads adapter internals: only bytes that crossed a socket, and public SDK
surfaces (``decimalai.export_status()``).

Item list (v1)
--------------
==========  ==========================================================
C1          at least one trace reaches the wire
C2          every trace passes the backend's own required-field validation
C3          llm_calls carry a model name and plausible token counts
C4          previews and rendered_input carry the real prompt/completion text,
            and every call of a run is recorded with the question it was given
C5          a multi-step run has >1 span, a parent link, and distinct names, and
            a tool's step goes by the name the agent's version lists it under
C6          agent_name is the one asked for, and the manifest belongs to it
C7          the same agent run twice does not mint a second manifest version
C7b         a degenerate run does not fabricate a manifest change
C8          skills rail: routing_id, offered names, and the prompt agrees
C9          N concurrent runs produce N uncontaminated traces
C10         a failing run produces exactly ONE trace, marked errored, that says why it failed and has no answer
C10b        a failing run says what it was asked
C11         a run writes nothing into the working directory
C12         when the adapter cannot do what was asked, it says so
C13         nothing is recorded as activated that the model did not ask for
C13b        a body the model DID pull is not silently dropped
C14         a skill's BODY reached the model, by any channel
C15         the adapter hands its caller each run's trace: once, a copy, safely
C16         a run inside the caller's decimalai.start_trace() ships as its child
C17         a tool call recorded as done carries what the tool returned
C18         the agent a run is routed for is the agent its trace is filed under
C19         every turn of a conversation is routed, on that turn's message
D1          …and each channel delivers ON ITS OWN (see the delivery axis below)
S1          a second documented shape constructs, traces once, and is routed
==========  ==========================================================

C1–C19 are the per-driver matrix: one capture per driver, in the adapter's own
resolved configuration. S1 grades extra phases of that SAME capture, one per
(driver, second documented shape) — see ``grade_shape``. D1 is a second axis over the SAME contract style — one
capture per (driver, body channel), with the other channel switched off — and is
graded by :func:`grade_delivery` rather than by an entry in ``ITEMS``, because
adding it to ``ITEMS`` would grade the adapter's default channel twice and vary
nothing. See ``delivery.py`` for why the axis exists.

C7b is the second clause of C7 ("a degenerate run does not fabricate a breaking
change") split into its own function so a framework that has no degenerate form
can declare that one clause N/A without silencing the first.

C13b is the mirror of C13 rather than a clause of it, for the same reason: a
prompt-injection rail genuinely has no model-initiated body pull to record, and
must be able to declare that one half N/A without silencing the half that
forbids fabricating an activation — which applies to every rail there is.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from decimalai.schema.manifest import OWN_TOOLS

from .delivery import (
    DEFAULT as DELIVERY_DEFAULT,
)
from .delivery import (
    MODE_CHANNELS,
    MODE_ENV,
    PROMPT_CHANNEL,
    TOOL_CHANNEL,
)
from .drivers import OBSERVER_TAMPER, Ctx
from .harness import Observation, Phase
from .isolation import body_sentinel

PASS = "pass"
FAIL = "fail"
NA = "na"


@dataclass(frozen=True)
class Result:
    item: str
    title: str
    status: str
    message: str


def _pass(item: str, title: str, message: str = "") -> Result:
    return Result(item, title, PASS, message)


def _fail(item: str, title: str, message: str) -> Result:
    return Result(item, title, FAIL, message)


def _summarize(problems: Iterable[str], limit: int = 3) -> str:
    """Join distinct problems, capped — a failure repeated 8 times reads once.

    Ordering is preserved (first-seen wins) so the message leads with the first
    thing that went wrong rather than whatever sorts first.
    """
    seen: List[str] = []
    for p in problems:
        if p not in seen:
            seen.append(p)
    head = "; ".join(seen[:limit])
    extra = len(seen) - limit
    return f"{head} (+{extra} more of the same kind)" if extra > 0 else head


# ── payload readers (generic; no framework knowledge) ────────────────────────

_ROLE_WORDS = {"system", "user", "assistant", "human", "ai", "tool", "function"}
#: Two unambiguous "this is a Python object, not text" shapes:
#: ``<pkg.Class object at 0x7f…>`` and ``Class(kwarg=…``.
#: Deliberately narrow. A preview that embeds structured JSON still carries the
#: text and is NOT flagged — inventing a stricter bar than every incumbent
#: adapter can meet turns C4 into noise. See README, "what v1 does not cover".
_REPR_RE = re.compile(
    r"<[\w.]+ object at 0x[0-9a-f]+>|\b[A-Za-z_][\w.]*\([a-z_]\w*="
)


def _strings(value: Any, out: List[str]) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _strings(v, out)


def _rendered_text(trace: Dict[str, Any]) -> str:
    """Everything the model was actually shown, as one string."""
    out: List[str] = []
    for call in trace.get("llm_calls") or []:
        _strings(call.get("rendered_input"), out)
    return "\n".join(out)


def _calls_without_the_question(traces: Sequence[Dict[str, Any]], ctx: Ctx) -> List[str]:
    """The model calls of ``ctx``'s run whose ``rendered_input`` lacks its question.

    Each call of a run is given the conversation so far, the question included, so
    each call's record has it, not only the first. A provider that keeps the
    conversation itself is sent only what is new after the first call (anthropic
    >= 2's message threads), and a trace that records what was sent shows no
    prompt and no history for any later call.

    A tool's result does not count: the stub tool echoes the question back.
    """
    problems: List[str] = []
    for t in traces:
        for i, call in enumerate(t.get("llm_calls") or []):
            shown: List[str] = []
            rendered = call.get("rendered_input")
            for entry in rendered if isinstance(rendered, list) else [rendered]:
                if not (isinstance(entry, dict) and entry.get("role") == "tool"):
                    _strings(entry, shown)
            if ctx.prompt_sentinel not in "\n".join(shown):
                problems.append(
                    f"{t.get('agent_name')}: llm_calls[{i}].rendered_input does not contain "
                    f"the prompt text ({ctx.prompt_sentinel!r}), which the model was given "
                    f"with the rest of the conversation; got {shown[:3]!r}"
                )
    return problems


#: Role stamped on a message that arrived as a bare string, so it carries no
#: role of its own. Deliberately a name no provider uses, so it can never
#: collide with a real role and never satisfy a role-scoped clause (C13's
#: clause 2 in particular: text with no attributable speaker is not evidence
#: that the MODEL asked for anything).
UNSTRUCTURED_ROLE = "<unstructured>"


def _rendered_messages(trace: Dict[str, Any]) -> List[Any]:
    """Every message object the model was shown, in order, across all llm_calls.

    Unlike :func:`_rendered_text` this keeps the message boundaries, because
    "which SPEAKER said this" is the whole difference between a skill being
    pasted into the system prompt and the model asking for it.
    """
    out: List[Any] = []
    for call in trace.get("llm_calls") or []:
        rendered = call.get("rendered_input")
        if isinstance(rendered, (list, tuple)):
            out.extend(rendered)
        elif rendered is not None:
            out.append(rendered)
    return out


def _role_messages(trace: Dict[str, Any]) -> List[Tuple[str, str]]:
    """``(role, text)`` per message. ``_rendered_text`` discards the role.

    ``text`` is every string reachable inside the message, joined — so a
    provider that nests content as ``[{"type": "text", "text": …}]`` is covered,
    and so is the openai-agents ``{"role": "assistant", "type": "function_call",
    "name": "load_skill", "content": "{…}"}`` shape.

    A ``rendered_input`` that is a bare string yields ``UNSTRUCTURED_ROLE``: it
    carries no role, so it can never satisfy a clause that asks who spoke. That
    is correct, not a gap — an adapter that flattens its prompt to one string
    has destroyed the evidence, and inferring a role from flattened text is
    exactly the guess C13 exists to forbid.
    """
    out: List[Tuple[str, str]] = []
    for msg in _rendered_messages(trace):
        parts: List[str] = []
        _strings(msg, parts)
        text = "\n".join(parts)
        role = (
            str(msg.get("role", "")).lower() if isinstance(msg, dict)
            else UNSTRUCTURED_ROLE
        )
        out.append((role or UNSTRUCTURED_ROLE, text))
    return out


def _tool_call_entries(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every ``llm_calls[].tool_calls[]`` entry — the model's own tool requests."""
    out: List[Dict[str, Any]] = []
    for call in trace.get("llm_calls") or []:
        for entry in call.get("tool_calls") or []:
            if isinstance(entry, dict):
                out.append(entry)
    return out


def _tool_spans(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Spans recording a tool execution."""
    return [
        s for s in (trace.get("spans") or [])
        if isinstance(s, dict) and s.get("span_type") == "tool"
    ]


def _flat(value: Any) -> str:
    """Every string inside ``value``, joined — for searching a nested preview."""
    out: List[str] = []
    _strings(value, out)
    return "\n".join(out)


def _output_text(trace: Dict[str, Any]) -> str:
    out: List[str] = []
    for call in trace.get("llm_calls") or []:
        _strings(call.get("output"), out)
    return "\n".join(out)


def _degenerate_preview(text: Optional[str]) -> Optional[str]:
    """Why this preview is junk, or None if it looks like real content."""
    if text is None:
        return "is null"
    if not text.strip():
        return "is empty"
    if text.strip().strip("'\"").lower() in _ROLE_WORDS:
        return f"is a bare role name ({text!r})"
    if _REPR_RE.search(text):
        return f"is a Python repr ({text[:80]!r})"
    return None


def _agent_names_expected(phase: Phase) -> set:
    return {c.agent_name for c in phase.ctxs}


def _ran_phases(obs: Observation) -> List[Phase]:
    return [p for p in obs.phases.values() if p.ran]


def _minted_for(obs: Observation, phases: Sequence[str], agent_name: str) -> List[str]:
    """Manifest ids MINTED (is_new) for ``agent_name`` during ``phases``."""
    minted: List[str] = []
    for name in phases:
        phase = obs.phases[name]
        for r in phase.manifest_posts:
            body = r.body if isinstance(r.body, dict) else {}
            resp = r.response if isinstance(r.response, dict) else {}
            if body.get("agent_name") == agent_name and resp.get("is_new"):
                minted.append(resp.get("manifest_id"))
    return minted


# ── the items ────────────────────────────────────────────────────────────────


def c1_emits(obs: Observation) -> Result:
    """At least one trace reaches the wire.

    Reaching the wire means the POST happened at all — whether the backend would
    have kept it is C2's question. This is the item that would have caught the
    LlamaIndex adapter shipping for months emitting nothing with a green suite.
    """
    item, title = "C1", "emits"
    main = obs.phase("main")
    if not main.attempted:
        seen = {f"{r.method} {r.path}" for r in main.requests}
        return _fail(
            item, title,
            f"the documented snippet ran and NOTHING was POSTed to /api/v1/traces. "
            f"Requests the adapter did make: {sorted(seen) or 'none at all'}",
        )
    return _pass(item, title, f"{len(main.attempted)} trace(s) POSTed")


def c2_ingest_valid(obs: Observation) -> Result:
    """Every trace passes the backend's own required-field validation.

    The probe applies the port of ``trace_service._validate_payload``. A failure
    here means the trace left the SDK and the real backend would have answered
    400 — the "it works locally, nothing shows up in the UI" defect.
    """
    item, title = "C2", "ingest_valid"
    rejected = obs.all_rejected
    if rejected:
        lines = []
        for r in rejected[:5]:
            lines.append(f"  HTTP {r.status} {r.path}: {'; '.join(r.errors)}")
        return _fail(
            item, title,
            f"{len(rejected)} trace POST(s) the backend would REJECT:\n" + "\n".join(lines),
        )
    if not obs.all_attempted:
        return _fail(item, title, "no trace was POSTed at all — nothing to validate (see C1)")
    return _pass(item, title, f"{len(obs.all_attempted)} trace(s) pass backend validation")


def c3_llm_calls(obs: Observation) -> Result:
    """``llm_calls`` present, with a model name and plausible token counts.

    Exact counts belong to the live tier; a stub model reports deterministic
    numbers, so here we assert presence and plausibility only.
    """
    item, title = "C3", "llm_calls"
    traces = obs.phase("main").attempted
    if not traces:
        return _fail(item, title, "no trace to inspect (see C1)")
    with_calls = [t for t in traces if t.get("llm_calls")]
    if not with_calls:
        return _fail(
            item, title,
            "no trace carried any llm_calls — the model turn never reached the wire",
        )
    problems: List[str] = []
    for t in with_calls:
        for i, call in enumerate(t["llm_calls"]):
            if not call.get("model_name"):
                problems.append(f"llm_calls[{i}]: model_name missing")
            for field in ("input_tokens", "output_tokens"):
                value = call.get(field)
                if value is None:
                    problems.append(f"llm_calls[{i}]: {field} absent")
                elif not isinstance(value, int) or value <= 0:
                    problems.append(f"llm_calls[{i}]: {field}={value!r} is not a positive int")
    if problems:
        return _fail(item, title, _summarize(problems))
    total = sum(len(t["llm_calls"]) for t in with_calls)
    return _pass(item, title, f"{total} llm_call(s) with model + token fields")


def c4_content(obs: Observation) -> Result:
    """Previews and ``rendered_input`` carry the real prompt/completion TEXT.

    Asserted against the sentinels the driver was told to put in the prompt and
    to have the stub model answer, which is how ``"system"`` / ``"assistant"`` /
    ``<object at 0x…>`` previews get caught without knowing the framework.
    """
    item, title = "C4", "content"
    traces = obs.phase("main").attempted
    if not traces:
        return _fail(item, title, "no trace to inspect (see C1)")
    ctx = obs.ctx
    problems: List[str] = []

    rendered = "\n".join(_rendered_text(t) for t in traces)
    outputs = "\n".join(_output_text(t) for t in traces)
    if ctx.prompt_sentinel not in rendered:
        problems.append(
            f"rendered_input does not contain the prompt text ({ctx.prompt_sentinel!r}); "
            f"got {rendered[:200]!r}"
        )
    else:
        problems += _calls_without_the_question(traces, ctx)
        nested = obs.phases.get("nested")
        if nested is not None and nested.ran and nested.ctxs:
            problems += _calls_without_the_question(_nested_runs(nested), nested.ctxs[0])
    if ctx.reply_sentinel not in outputs:
        problems.append(
            f"llm_call output does not contain the completion text "
            f"({ctx.reply_sentinel!r}); got {outputs[:200]!r}"
        )

    ins = [t.get("user_input_preview") for t in traces]
    outs = [t.get("final_output_preview") for t in traces]
    if not any(p and ctx.prompt_sentinel in p for p in ins):
        junk = [_degenerate_preview(p) for p in ins]
        problems.append(
            f"no user_input_preview contains the prompt text; previews: "
            f"{[j or 'looks like content but not the prompt' for j in junk]}"
        )
    if not any(p and ctx.reply_sentinel in p for p in outs):
        junk = [_degenerate_preview(p) for p in outs]
        problems.append(
            f"no final_output_preview contains the completion text; previews: "
            f"{[j or 'looks like content but not the completion' for j in junk]}"
        )

    for t in traces:
        for name, value in (
            ("user_input_preview", t.get("user_input_preview")),
            ("final_output_preview", t.get("final_output_preview")),
        ):
            why = _degenerate_preview(value)
            if why:
                problems.append(f"{name} {why}")
        for i, call in enumerate(t.get("llm_calls") or []):
            # The completion itself, not a preview of it: a consumer reading
            # llm_call.output.content to show "what the model said" must not get
            # a repr of the framework's response object.
            content = (call.get("output") or {}).get("content")
            if isinstance(content, str) and _REPR_RE.search(content):
                problems.append(
                    f"llm_calls[{i}].output.content is a Python repr, not the "
                    f"completion ({content[:120]!r})"
                )
            for j, entry in enumerate(call.get("rendered_input") or []):
                shown = entry.get("content") if isinstance(entry, dict) else None
                if isinstance(shown, str) and _REPR_RE.search(shown):
                    problems.append(
                        f"llm_calls[{i}].rendered_input[{j}].content is a Python repr, "
                        f"not the message text ({shown[:120]!r})"
                    )
        for span in t.get("spans") or []:
            for name in ("input_preview", "output_preview"):
                value = span.get(name)
                if value is None:
                    continue  # absence is C5's problem, not junk
                why = _degenerate_preview(value)
                if why:
                    problems.append(f"span {span.get('name')!r} {name} {why}")

    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(item, title, "prompt and completion text present in previews and rendered_input")


def c5_structure(obs: Observation) -> Result:
    """A multi-step run produces >1 span, a parent link, and distinguishable names. A tool's step is called what
    the tool is: the platform finds the runs that used a tool by that name (a pull request that removed "refund"
    was told that no run had used it, because the steps were called "execute_tool refund")."""
    item, title = "C5", "structure"
    traces = obs.phase("main").attempted
    if not traces:
        return _fail(item, title, "no trace to inspect (see C1)")
    best = max(traces, key=lambda t: len(t.get("spans") or []))
    spans = best.get("spans") or []
    if len(spans) < 2:
        return _fail(
            item, title,
            f"a multi-step run produced {len(spans)} span(s) — the trace is flat, so the "
            f"steps cannot be told apart in the waterfall",
        )
    ids = {s.get("id") for s in spans}
    linked = [s for s in spans if s.get("parent_span_id") in ids]
    if not linked:
        return _fail(
            item, title,
            f"{len(spans)} spans and not one parent link — every span claims to be a root",
        )
    names = [s.get("name") for s in spans]
    if len({n for n in names if n}) < 2:
        return _fail(item, title, f"span names are indistinguishable: {names}")
    listed = {part.get("component_name") for phase in _ran_phases(obs) for post in phase.manifest_posts
              for part in (post.body or {}).get("components") or [] if part.get("component_type") == "tool"} | OWN_TOOLS
    odd = sorted({s["name"] for t in obs.all_attempted for s in t.get("spans") or [] if s.get("span_type") == "tool"} - listed)
    if odd:
        return _fail(
            item, title,
            f"tool steps called {odd}, and the agent's versions list {sorted(listed)} — "
            f"nobody can tell which runs used which tool",
        )
    return _pass(
        item, title,
        f"{len(spans)} spans, {len(linked)} parent link(s), {len(set(names))} distinct names",
    )


def c6_identity(obs: Observation) -> Result:
    """The trace's agent_name is the one asked for, and its manifest belongs to it.

    Two defects at once: an adapter that keeps shipping the FIRST agent's name
    after a second agent runs, and one that stamps agent A's manifest_id on
    agent B's trace (a process-global manifest id).
    """
    item, title = "C6", "identity"
    problems: List[str] = []
    checked = 0
    for phase in _ran_phases(obs):
        expected = _agent_names_expected(phase)
        for t in phase.attempted:
            checked += 1
            name = t.get("agent_name")
            if name not in expected:
                problems.append(
                    f"[{phase.name}] agent_name={name!r}, driver asked for one of {sorted(expected)}"
                )
                continue
            mid = t.get("manifest_id")
            if not mid:
                continue  # absence is C2's rejection, not an identity mix-up
            owner = obs.probe.manifest_owner(mid)
            if owner is None:
                problems.append(
                    f"[{phase.name}] {name!r} carries manifest_id {mid} which was never "
                    f"registered — it belongs to no agent"
                )
            elif owner != name:
                problems.append(
                    f"[{phase.name}] {name!r} carries manifest_id {mid}, registered for "
                    f"{owner!r}"
                )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(item, title, f"{checked} trace(s) name their own agent and manifest")


def c7_manifest_stable(obs: Observation) -> Result:
    """Running the same agent twice does not mint a second manifest version."""
    item, title = "C7", "manifest_stable"
    minted = _minted_for(obs, ("main", "repeat"), obs.ctx.agent_name)
    if not minted:
        return _fail(
            item, title,
            "the agent ran twice and no manifest was ever registered for it — there is "
            "nothing for a trace's manifest_id to point at",
        )
    if len(minted) > 1:
        return _fail(
            item, title,
            f"two identical runs minted {len(minted)} manifest versions ({minted}) — the "
            f"version history now shows a change that never happened",
        )
    return _pass(item, title, f"one manifest ({minted[0]}) across both runs")


def c7b_manifest_no_fabrication(obs: Observation) -> Result:
    """A degenerate run (no model, no tools) does not fabricate a manifest change."""
    item, title = "C7b", "manifest_no_fabrication"
    phase = obs.phases["degenerate"]
    minted = _minted_for(obs, ("degenerate",), obs.ctx.agent_name)
    if minted:
        return _fail(
            item, title,
            f"a run with nothing to declare registered {len(minted)} new manifest "
            f"version(s) ({minted}) — the diff will read the absent model/tools as "
            f"deletions the user never made",
        )
    return _pass(item, title, f"{len(phase.attempted)} degenerate trace(s), no new manifest")


def c8_skills_rail(obs: Observation) -> Result:
    """Routing id present, offered names recorded, and the prompt actually agrees.

    Run across several lanes, because the rail's characteristic defect is a
    shared one: a router singleton whose per-call rails (routing_id, offered
    names) leak from one run into the next, so a trace claims a routing decision
    that belongs to somebody else's turn.
    """
    item, title = "C8", "skills_rail"
    phase = obs.phase("skills")
    traces = phase.attempted
    if not traces:
        return _fail(
            item, title,
            "the skills-rail run produced no trace at all — the rail cannot be graded "
            "because nothing reached the wire",
        )
    offered_by_probe = {s["name"] for s in obs.probe.skills}
    problems: List[str] = []
    for t in traces:
        if not t.get("routing_id"):
            problems.append(
                "routing_id absent — the offered→activated join cannot close, so this "
                "run contributes nothing to skill effectiveness"
            )
        recorded = set(t.get("skills_offered_in_prompt") or [])
        if recorded != offered_by_probe:
            problems.append(
                f"skills_offered_in_prompt={sorted(recorded)} but the router offered "
                f"{sorted(offered_by_probe)}"
            )
        prompt = _rendered_text(t)
        missing_in_prompt = sorted(n for n in recorded if n not in prompt)
        if missing_in_prompt:
            problems.append(
                f"claims to have offered {missing_in_prompt} but those names are not in "
                f"the prompt the model was shown"
            )

    # One routing decision per run: a shared routing_id double-counts one
    # decision across several runs and corrupts the effectiveness join.
    routing_ids = [t.get("routing_id") for t in traces if t.get("routing_id")]
    if len(set(routing_ids)) != len(routing_ids):
        problems.append(
            f"{len(routing_ids)} runs share {len(set(routing_ids))} routing_id(s) — a "
            f"routing decision leaked between runs: {routing_ids}"
        )
    if len(traces) != len(phase.ctxs):
        problems.append(
            f"{len(phase.ctxs)} rail runs produced {len(traces)} trace(s)"
        )
    # Each lane's trace must carry its OWN prompt and nobody else's, and the
    # routing_id it reports must be the one the router minted FOR THAT prompt.
    # The provenance check is what turns "two lanes happened to collide" into a
    # deterministic statement about whose routing decision this trace stole.
    for t in traces:
        text = _rendered_text(t)
        mine = [c for c in phase.ctxs if c.prompt_sentinel in text]
        if len(mine) != 1:
            problems.append(
                f"a rail trace carries {len(mine)} lane prompts "
                f"({[c.prompt_sentinel for c in mine]}) — expected exactly its own"
            )
            continue
        query = obs.probe.routing_queries.get(t.get("routing_id"))
        if query is not None and mine[0].prompt_sentinel not in query:
            problems.append(
                f"the run asking about {mine[0].prompt_sentinel!r} reports routing_id "
                f"{t.get('routing_id')}, which the router minted for a DIFFERENT run's "
                f"query ({query[:80]!r}) — the routing rail crossed runs"
            )

    # Any skill whose BODY the probe actually served must be recorded as delivered.
    served = {
        r.path.rsplit("/", 2)[-2]
        for r in phase.requests
        if r.method == "GET" and r.path.endswith("/body") and r.accepted
    }
    if served:
        delivered = set()
        for t in traces:
            delivered |= set(t.get("skills_delivered") or [])
            delivered |= set(t.get("skills_loaded_by_agent") or [])
        missing = sorted(served - delivered)
        if missing:
            problems.append(
                f"the router served the body of {missing} but no trace records them as "
                f"delivered/loaded"
            )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"{len(traces)} rail run(s): distinct routing_ids, "
        f"{sorted(offered_by_probe)} offered and in-prompt",
    )


def c9_isolation(obs: Observation) -> Result:
    """N concurrent runs produce N traces with no cross-contamination."""
    item, title = "C9", "isolation"
    phase = obs.phases["concurrent"]
    lanes = {c.agent_name: c for c in phase.ctxs}
    traces = phase.attempted
    problems: List[str] = []

    if len(traces) != len(lanes):
        problems.append(
            f"{len(lanes)} concurrent runs produced {len(traces)} trace(s) "
            f"(agent_names: {sorted(t.get('agent_name') for t in traces)})"
        )
    names = [t.get("agent_name") for t in traces]
    if sorted(n for n in names if n) != sorted(lanes):
        problems.append(f"agent_names on the wire {sorted(names)} != lanes {sorted(lanes)}")

    seen_spans: Dict[str, str] = {}
    for t in traces:
        name = t.get("agent_name")
        lane = lanes.get(name)
        if lane is not None:
            text = _rendered_text(t) + "\n" + _output_text(t)
            foreign = [
                c.prompt_sentinel for c in phase.ctxs
                if c.agent_name != name and c.prompt_sentinel in text
            ]
            if foreign:
                problems.append(f"{name}'s trace carries another lane's prompt: {foreign}")
            if lane.prompt_sentinel not in text:
                problems.append(f"{name}'s trace does not carry its OWN prompt")
        for span in t.get("spans") or []:
            sid = span.get("id")
            if sid in seen_spans and seen_spans[sid] != name:
                problems.append(f"span {sid} appears in both {seen_spans[sid]} and {name}")
            seen_spans[sid] = name

    routing_ids = [t.get("routing_id") for t in traces if t.get("routing_id")]
    if len(set(routing_ids)) != len(routing_ids):
        problems.append(f"routing_ids are shared across lanes: {routing_ids}")

    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(item, title, f"{len(traces)} lanes, no contamination")


def c10_error_path(obs: Observation) -> Result:
    """A failing run produces exactly ONE trace, marked errored, that says why and gives no answer."""
    item, title = "C10", "error_path"
    phase = obs.phases["error"]
    traces = phase.attempted
    if len(traces) != 1:
        return _fail(
            item, title,
            f"a failing run produced {len(traces)} trace(s); exactly 1 is the contract "
            f"(0 = the failure is invisible, >1 = the same failure is double-counted)",
        )
    (trace,) = traces
    problems: List[str] = []
    if trace.get("status") != "error":
        problems.append(
            f"the failing run's trace is status={trace.get('status')!r} — a failed run recorded as a "
            f"success is worse than no trace"
        )
    if not trace.get("error_message"):
        problems.append("it says nothing of why the run failed (no error_message)")
    answer = trace.get("final_output") or trace.get("final_output_preview")
    if answer:
        problems.append(f"it has an answer: {answer[:80]!r}")
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(item, title, "one trace, status=error, with the reason")


def c10b_error_question(obs: Observation) -> Result:
    """A failing run says what it was asked: the first thing somebody who looks into it wants to know."""
    item, title = "C10b", "error_question"
    phase = obs.phases["error"]
    asked = (phase.ctxs or [obs.ctx])[0].prompt_sentinel
    silent = [trace.get("user_input_preview") for trace in phase.attempted
              if asked not in (trace.get("user_input_preview") or "")]
    if silent or not phase.attempted:
        return _fail(item, title, f"the failing run's trace does not say what was asked: {silent or 'no trace'}")
    return _pass(item, title, "the failing run's trace carries the question")


def c11_no_side_effects(obs: Observation) -> Result:
    """The run writes nothing into the working directory the user did not ask for."""
    item, title = "C11", "no_side_effects"
    dirty = {p.name: p.new_paths for p in _ran_phases(obs) if p.new_paths}
    if dirty:
        detail = "; ".join(f"[{k}] {sorted(v)[:8]}" for k, v in dirty.items())
        return _fail(
            item, title,
            f"the run left files in the working directory: {detail}",
        )
    return _pass(item, title, "cwd unchanged in every phase")


def c12_loud_failure(obs: Observation) -> Result:
    """When the adapter cannot do what was asked, it says so.

    Two generic cases, both derived from what the wire shows rather than from
    any framework's internals: a phase that emitted nothing, and a trace the
    backend refused. Either is allowed to happen — silently is not.
    """
    item, title = "C12", "loud_failure"
    problems: List[str] = []
    for phase in _ran_phases(obs):
        loud = bool(phase.logs or phase.warnings or phase.exception)
        if not phase.attempted and not loud:
            problems.append(
                f"[{phase.name}] emitted no trace and raised/logged nothing — a silent no-op"
            )
        if phase.rejected and not (phase.export_failed_delta or phase.logs):
            problems.append(
                f"[{phase.name}] {len(phase.rejected)} trace(s) were rejected by the "
                f"backend and neither export_status() nor a warning reported it"
            )
    if problems:
        return _fail(item, title, "; ".join(problems))
    return _pass(item, title, "no silent no-ops")


# ── activation (C13, C13b) ───────────────────────────────────────────────────
#
# The three rungs of the skills ladder are OFFERED (the menu row was in the
# prompt), DELIVERED (the body reached the model) and ACTIVATED (the model
# actually asked for it). C8 grades the first two. These two grade the third,
# from opposite sides: C13 forbids recording an activation the model never
# asked for, C13b forbids dropping one it did.
#
# Asymmetry is deliberate. A fabricated activation is strictly worse than a
# missing one: it is indistinguishable downstream from a real one, it becomes a
# TraceSkillActivation row, it feeds router_activated_count and the activation
# rate the product reports, and it is blended back into ranking — so a skill
# that was merely pasted into a prompt gets PROMOTED over one that was used.
# An omission only under-reports. When only one of the two can hold, C13 wins.
#
# The ceiling is stated rather than hidden: the strongest thing any of this
# proves is that the MODEL ASKED FOR THE BODY. A model can pull a body and
# ignore it. Neither item claims the skill changed the output.

#: Roles whose text is never evidence of activation. A body in a system or
#: developer message is the router DELIVERING it; a name in a user message is
#: the user typing it. Counting either promotes a rung the model never climbed.
_NOT_EVIDENCE_ROLES = ("system", "developer", "user", "human")

#: Roles a tool RESULT arrives under. This message exists only because
#: something asked for it, which is why it counts where a system message does not.
_TOOL_RESULT_ROLES = ("tool", "function")


def _activated_names(trace: Dict[str, Any]) -> set:
    """The activation set the platform will actually persist for this trace.

    Both wire fields, unioned and deduped by name — which is precisely what the
    backend does before writing ``TraceSkillActivation`` rows. Grading
    ``active_skills`` alone would grade a field; this grades the number.
    """
    names = {
        (e.get("name") if isinstance(e, dict) else e)
        for e in (trace.get("active_skills") or [])
    }
    names |= set(trace.get("skills_loaded_by_agent") or [])
    return {n for n in names if isinstance(n, str) and n.strip()}


def _body_signature(body: str) -> str:
    """A short string that appears in this skill's body and in no menu row.

    The longest line, capped. Menu rows carry the NAME and the description; only
    a delivered or loaded body carries the prose. Using the name alone would
    make a menu row look like a body, which is the exact confusion these items
    exist to prevent.
    """
    lines = [ln.strip() for ln in (body or "").splitlines() if ln.strip()]
    return max(lines, key=len)[:40] if lines else ""


def _activation_evidence(trace: Dict[str, Any], name: str, sig: str) -> List[str]:
    """Every model-initiated channel in THIS trace that asked for ``name``.

    Per-trace on purpose. C8's delivered check is phase-level, so a rail that
    leaked a loaded name between two concurrent runs still satisfies it; here
    the corroboration has to live in the same payload as the claim.

    Four accepted forms, strongest last-resort first:

    * a tool/function-role message carrying the body signature — the tool RESULT
      coming back. The only form present on every tool loop, which is why it is
      accepted at all;
    * a tool span that names the skill on the way IN and returns the body on the
      way OUT;
    * a ``tool_calls`` entry whose arguments name the skill — the model's own output;
    * an assistant ``function_call`` message naming it — likewise.

    NOT evidence, ever: the name or the body appearing in a system, developer or
    user message. That is the router delivering, or the user typing. Several
    channels are accepted rather than one because they differ per framework
    (pydantic-ai, for one, has ``tool_calls`` but no tool span), and because an item that
    hardcodes one channel breaks the day an adapter legitimately changes it.
    """
    found: List[str] = []
    if sig and any(
        role in _TOOL_RESULT_ROLES and sig in text
        for role, text in _role_messages(trace)
    ):
        found.append("tool-role body")
    for span in _tool_spans(trace):
        if not sig:
            break
        if name in _flat(span.get("input_preview")) and sig in _flat(
            span.get("output_preview")
        ):
            found.append(f"{span.get('name') or 'tool'} span input+output")
            break
    for entry in _tool_call_entries(trace):
        args = entry.get("args") if "args" in entry else entry.get("arguments")
        if name in _flat(args):
            found.append("model tool_call args")
            break
    for msg in _rendered_messages(trace):
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role", "")).lower() != "assistant":
            continue
        if str(msg.get("type", "")).lower() != "function_call":
            continue
        if name in _flat(msg):
            found.append("assistant function_call")
            break
    return found


def _served_bodies(phase: Phase) -> set:
    """Skills whose body the probe's router actually handed over on this rail."""
    return {
        r.path.rsplit("/", 2)[-2]
        for r in phase.requests
        if r.method == "GET" and r.path.endswith("/body") and r.accepted
    }


def c13_skills_activation(obs: Observation) -> Result:
    """Nothing is recorded as activated that the model did not itself ask for."""
    item, title = "C13", "skills_activation"
    phase = obs.phase("skills")
    traces = phase.attempted
    if not traces:
        return _fail(
            item, title,
            "the skills-rail run produced no trace at all — activation cannot be "
            "graded because nothing reached the wire",
        )
    bodies = {s["name"]: s.get("body", "") for s in obs.probe.skills}
    offered_by_probe = set(bodies)
    sigs = {n: _body_signature(b) for n, b in bodies.items()}
    served = _served_bodies(phase)
    never_served = offered_by_probe - served

    problems: List[str] = []
    activated_total: set = set()
    per_trace: List[int] = []
    forms: List[str] = []

    for t in traces:
        activated = _activated_names(t)
        per_trace.append(len(activated))
        activated_total |= activated
        recorded_offered = set(t.get("skills_offered_in_prompt") or [])
        roles = _role_messages(t)

        for name in sorted(activated):
            # ── clause 1: offered first ──────────────────────
            if name not in recorded_offered:
                problems.append(
                    f"{name} is recorded as activated but is not in this trace's "
                    f"skills_offered_in_prompt ({sorted(recorded_offered)}) — an "
                    f"activation the router never offered can never join a "
                    f"routing_decision, so it inflates the activated numerator "
                    f"against an offered denominator that does not contain it"
                )
            if name not in offered_by_probe:
                problems.append(
                    f"{name} is recorded as activated but the router never offered it "
                    f"at all — it offered {sorted(offered_by_probe)}"
                )

            # ── clause 2: model-initiated evidence, in THIS trace ──
            sig = sigs.get(name, "")
            found = _activation_evidence(t, name, sig)
            if found:
                forms.extend(found)
                continue
            where = sorted(
                {
                    role for role, text in roles
                    if name in text or (sig and sig in text)
                }
            )
            if where:
                seen = (
                    f"the only place it appears in this trace is a "
                    f"{'/'.join(where)}-role message: that is "
                    f"{'DELIVERED' if any(r in _NOT_EVIDENCE_ROLES for r in where) else 'PRESENT'}"
                    f", not activated"
                )
            else:
                seen = "it appears nowhere in this trace's messages at all"
            problems.append(
                f"{name} is recorded as activated but nothing in this trace shows the "
                f"MODEL asking for it — no tool-role message carrying its body, no tool "
                f"span naming it, no tool_call argument, no assistant function_call; "
                f"{seen}"
            )

        # ── clause 4: hash fidelity ──────────────────────────
        for entry in t.get("active_skills") or []:
            if not isinstance(entry, dict):
                continue
            name, digest = entry.get("name"), entry.get("hash")
            if not name or not digest or name not in served:
                continue
            expected = hashlib.sha256(
                (bodies.get(name) or "").encode("utf-8")
            ).hexdigest()
            got = str(digest)
            # The prefix is an encoding detail the SDK normalises in both
            # directions; the DIGEST is the thing that resolves a version.
            got_bare = got[len("sha256:"):] if got.startswith("sha256:") else got
            if got_bare != expected:
                problems.append(
                    f"{name} is recorded as activated with hash {got!r}, but the body "
                    f"the router served hashes to sha256:{expected} — a wrong hash "
                    f"resolves the activation to a skill VERSION that never ran, "
                    f"silently misattributing per-version effectiveness"
                )

    # ── clause 3: never-served control ───────────────────────
    # conformance-skill-beta is offered on every lane and its body is served on
    # none, so any offered→activated promotion shows up here with no fixture change.
    fabricated = sorted(activated_total & never_served)
    if fabricated:
        problems.append(
            f"{fabricated} recorded as activated although the router never served a "
            f"body for them on this rail (offered {sorted(offered_by_probe)}, served "
            f"{sorted(served)}) — an offered menu row promoted to an activation"
        )

    if problems:
        return _fail(item, title, _summarize(problems))
    if not activated_total:
        # Say only what this item graded. The message used to assert
        # "the strongest observable rung is delivered" unconditionally, without
        # consulting `served`, the rendered text, or anything else — so on a rail
        # that delivered NOTHING, the one line a human reads in the matrix told
        # them delivery had happened. C14 now owns the delivery verdict; C13
        # reports the absence of activation and nothing more.
        return _pass(
            item, title,
            f"{len(traces)} rail run(s) recorded no activation — expected on a "
            f"prompt-injection rail, where the model never asks for a skill by "
            f"name. Whether a body actually reached it is C14's verdict, not this one",
        )
    counts = set(per_trace)
    shape = (
        f"{counts.pop()} activation each" if len(counts) == 1
        else f"{sum(per_trace)} activations across the phase"
    )
    return _pass(
        item, title,
        f"{len(traces)} run(s), {shape} ({sorted(activated_total)}), corroborated by "
        f"{' + '.join(sorted(set(forms)))}",
    )


def c13b_skills_activation_recorded(obs: Observation) -> Result:
    """The mirror of C13: a body the model DID pull is not silently dropped.

    C13 stops a rung being invented. This stops one being lost. A model-initiated
    body pull that never reaches ``active_skills`` / ``skills_loaded_by_agent``
    biases effectiveness the other way — a skill that was genuinely used scores
    as though it were never touched.
    """
    item, title = "C13b", "skills_activation_recorded"
    phase = obs.phase("skills")
    traces = phase.attempted
    if not traces:
        return _fail(
            item, title,
            "the skills-rail run produced no trace at all — a dropped activation "
            "cannot be graded because nothing reached the wire",
        )
    bodies = {s["name"]: s.get("body", "") for s in obs.probe.skills}
    sigs = {n: _body_signature(b) for n, b in bodies.items()}

    problems: List[str] = []
    pulled_total: set = set()
    for t in traces:
        activated = _activated_names(t)
        pulled = {
            name
            for role, text in _role_messages(t)
            if role in _TOOL_RESULT_ROLES
            for name, sig in sigs.items()
            if sig and sig in text
        }
        pulled_total |= pulled
        missing = sorted(pulled - activated)
        if missing:
            problems.append(
                f"the model pulled the body of {missing} into this run — it comes back "
                f"in a tool-role message — but the trace records "
                f"{sorted(activated) or 'nothing'} as activated; a real activation "
                f"dropped on the floor under-reports the skill that was actually used"
            )
        # ── the activation carries the VERSION the model saw ──
        # A tool-loaded body is served with a content_hash (the probe serves one
        # the way the platform does). The activation row must record it, and it
        # must be the hash of the body that was served — otherwise the measured
        # lift cannot be joined back to the skill VERSION that produced it. Only
        # names the model actually pulled: on a prompt-injection rail there is no
        # activation row for a hash to live on, and stamping one there would be
        # a fabricated activation (C13 fails that payload).
        hashes = {
            e.get("name"): e.get("hash")
            for e in (t.get("active_skills") or [])
            if isinstance(e, dict)
        }
        for name in sorted(pulled & activated):
            expected = "sha256:" + hashlib.sha256(
                (bodies.get(name) or "").encode("utf-8")
            ).hexdigest()
            got = hashes.get(name)
            got_norm = (
                got if not got or str(got).startswith("sha256:") else f"sha256:{got}"
            )
            if not got:
                problems.append(
                    f"the model pulled {name} and the router served its body with "
                    f"content_hash {expected}, but the trace records the activation "
                    f"with skill_hash null — the measured lift cannot be joined back "
                    f"to the skill VERSION that produced it"
                )
            elif got_norm != expected:
                problems.append(
                    f"{name} activated with hash {got!r} but the served body hashes "
                    f"to {expected}"
                )
    if problems:
        return _fail(item, title, _summarize(problems))
    if not pulled_total:
        return _pass(
            item, title,
            f"{len(traces)} rail run(s), no model-initiated body pull to record",
        )
    return _pass(
        item, title,
        f"{len(traces)} rail run(s): every body the model pulled "
        f"({sorted(pulled_total)}) is recorded as activated",
    )


def c14_skills_body_delivered(obs: Observation) -> Result:
    """A skill's BODY reached the model — by any channel.

    THE ITEM THIS SUITE DID NOT HAVE, and the reason a shipped agent could
    answer a customer with one sentence about its own tooling while this matrix
    printed 14 pass / 0 FAIL.

    The skills ladder has three rungs — OFFERED (a menu row naming the skill),
    DELIVERED (its bytes in front of the model), ACTIVATED (the model asked for
    it). C8 grades OFFERED. C13/C13b grade ACTIVATED. DELIVERED was graded only
    as a converse: C8's clause sits behind ``if served:``, so a rail that fetches
    ZERO bodies satisfies it vacuously — the guard fires only when delivery has
    already happened. Verified: the suite is byte-identically green with the body
    channel working and with it dead.

    This item grades the OUTCOME, so no adapter can decline it on capability
    grounds. "This adapter has no way to deliver a body" is not an exemption,
    it is the finding: an adapter with no tool loop is exactly the one for which
    prompt injection is the ONLY channel, so it is where a False default is
    fatal rather than merely suboptimal.

    Gated on ``has_skills_rail`` alone — a framework that was never offered a
    skill genuinely cannot deliver one. It is deliberately NOT gated on
    ``model_can_load_skill_bodies``: that flag says which CHANNEL is available,
    and this item does not care which channel carried the bytes.
    """
    item, title = "C14", "skills_body_delivered"
    phase = obs.phase("skills")
    traces = phase.attempted
    if not traces:
        return _fail(
            item, title,
            "the skills-rail run produced no trace at all — delivery cannot be "
            "graded because nothing reached the wire",
        )

    bodies = {s["name"]: s.get("body", "") for s in obs.probe.skills}
    # Prefer the fixture's explicit sentinel over the longest-line heuristic:
    # a menu row can never contain it, whatever the skill's prose looks like.
    sentinels = {n: (body_sentinel(b) or _body_signature(b)) for n, b in bodies.items()}

    delivered_by_trace: List[str] = []
    for t in traces:
        rendered = _rendered_text(t)
        hit = ""
        for name, sig in sentinels.items():
            if not sig:
                continue
            if sig in rendered:
                hit = f"{name} (in the prompt the model was shown)"
                break
            if any(
                role in _TOOL_RESULT_ROLES and sig in text
                for role, text in _role_messages(t)
            ):
                hit = f"{name} (returned by a tool call)"
                break
        delivered_by_trace.append(hit)

    delivered = [h for h in delivered_by_trace if h]
    if not delivered:
        offered = sorted(bodies)
        return _fail(
            item, title,
            f"the rail offered {offered} across {len(traces)} run(s) and delivered "
            "ZERO bodies by any channel: no body text in what the model was shown, "
            "and no tool-role message carrying one. The model was handed a MENU it "
            "has no mechanism to read, so a skill cannot influence its answer and "
            "activation is structurally impossible. Check that this adapter has at "
            "least one body channel: a registered load_skill tool, or "
            "inject_skill_body resolving True (see DecimalConfig.resolve_inject_body).",
        )

    return _pass(
        item, title,
        f"{len(delivered)}/{len(traces)} rail run(s) put a skill body in front of "
        f"the model — {delivered[0]}",
    )


# ── the caller's side of a run (C15, C16) ────────────────────────────────────
#
# An application wraps a framework run in work of its own — a request, a
# session, a `decimalai.start_trace()` — and needs two things back from the
# adapter that traces it. They fail independently, so they are two items:
#
#   C15 — the run's own trace, HANDED OVER (`on_trace`). The adapter mints that
#         trace's id where the caller cannot see it (on the OTel rail, on the
#         exporter's thread), and it is the trace the platform writes the run's
#         usage receipt against. A caller that cannot name it cannot check that
#         its use was counted.
#   C16 — the run's trace FILED UNDER the caller's (`parent_trace_id`). The
#         router stamps a delivery onto the caller's enclosing trace as well
#         (`skill_router._stamp_active_trace`), and the platform credits the use
#         once only when the run's trace is that trace's linked child (platform
#         `public_skill_usage.suppress_wrapper_duplicates`). Unlinked, every
#         delivery is credited twice.
#
# Both are graded on the `nested` phase: the documented snippet, run inside a
# `decimalai.start_trace()` the HARNESS opens, with the suite's observer
# (`drivers.trace_observer`) as the adapter's `on_trace`. That observer records
# what it is handed, edits it, and raises — so one run grades the argument, the
# copy and the isolation. Gated together on `has_invocation_observer`, which
# test_coverage reads off each adapter's own `instrument()` signature.

#: What an observer is handed, on every adapter that has one.
OBSERVED_TRACE_TYPE = "decimalai.schema.trace.RunTrace"

#: Fields the observed copy must agree with the wire on: the run's identity, as
#: the caller will record it, and the receipt-bearing rails it will read.
_OBSERVED_IDENTITY = (
    "id", "parent_trace_id", "agent_name", "status", "routing_id",
    "skills_delivered",
)


def _nested_runs(phase: Phase) -> List[Dict[str, Any]]:
    """The run's own traces in the nested phase — all but the enclosing one."""
    enclosing = set(phase.enclosing_trace_ids)
    return [t for t in phase.attempted if str(t.get("id")) not in enclosing]


def c15_invocation_observer(obs: Observation) -> Result:
    """The adapter hands its caller each run's trace — once, as a copy, safely.

    Three clauses, each a property the LangChain and ADK observers already have
    and every adapter with an ``on_trace`` owes:

    * **once per run, with that run's trace** — every run trace on the wire was
      handed over exactly once, as a ``RunTrace``, agreeing with the wire on the
      run's identity (id, parent, agent, status, routing id, delivered names);
    * **a detached copy** — the observer's edit to what it was handed must not
      reach the wire;
    * **isolated** — the observer raises, and neither the caller's run nor the
      trace's export may notice.
    """
    item, title = "C15", "invocation_observer"
    phase = obs.phases["nested"]
    if not phase.ran:
        return _fail(
            item, title,
            f"the nested phase did not run ({phase.na_reason}) — there is no "
            f"observed run to grade",
        )
    runs = _nested_runs(phase)
    if not runs:
        return _fail(
            item, title,
            "the run inside the enclosing decimalai.start_trace() had shipped no "
            "trace of its own by the time decimalai.flush() returned, so there was "
            "nothing to hand the observer — no trace at all, or one still queued "
            "where flush() does not reach",
        )
    observed = phase.observed
    if not observed:
        return _fail(
            item, title,
            f"{len(runs)} run trace(s) reached the wire and the on_trace observer was "
            f"never called — the caller cannot name the trace that carries this "
            f"run's usage receipt",
        )

    problems: List[str] = []
    if phase.exception is not None:
        problems.append(
            f"the run raised {phase.exception} — the observer is the caller's code, "
            f"and one that fails must cost the caller's run nothing"
        )
    wrong_type = sorted({str(o.get("type")) for o in observed} - {OBSERVED_TRACE_TYPE})
    if wrong_type:
        problems.append(
            f"the observer was handed {wrong_type}, not a {OBSERVED_TRACE_TYPE} — "
            f"the argument every observer adapter hands over"
        )
    wire = {str(t.get("id")): t for t in runs}
    handed: Dict[str, int] = {}
    for entry in observed:
        tid = str((entry.get("trace") or {}).get("id"))
        handed[tid] = handed.get(tid, 0) + 1
    for tid, count in handed.items():
        if count > 1:
            problems.append(
                f"trace {tid} was handed to the observer {count} times — once per "
                f"run is the contract"
            )
        if tid not in wire:
            problems.append(
                f"the observer was handed trace {tid}, and no trace with that id "
                f"reached the wire — the caller recorded a run the platform never "
                f"received (did the failing observer cost the run its export?)"
            )
    for tid in wire:
        if tid not in handed:
            problems.append(f"trace {tid} reached the wire and was never handed to the observer")
    for entry in observed:
        mine = entry.get("trace") or {}
        shipped = wire.get(str(mine.get("id")))
        if shipped is None:
            continue
        for name in _OBSERVED_IDENTITY:
            if mine.get(name) != shipped.get(name):
                problems.append(
                    f"the observer was handed {name}={mine.get(name)!r} but the trace "
                    f"that shipped says {shipped.get(name)!r} — the caller records a "
                    f"different run from the one the platform received"
                )
    tampered = sorted(tid for tid, t in wire.items() if OBSERVER_TAMPER in _flat(t))
    if tampered:
        problems.append(
            f"the observer's edit to the trace it was handed reached the wire on "
            f"{tampered} — it was handed the trace being exported, not a copy, so "
            f"caller code can rewrite what the platform receives"
        )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"{len(runs)} run trace(s), each handed to the observer once as a detached "
        f"RunTrace matching the wire; the observer raised and the run and its "
        f"export carried on",
    )


def c16_parent_link(obs: Observation) -> Result:
    """A run made inside the caller's ``decimalai.start_trace()`` ships as its child.

    The link the LangChain adapter makes from the enclosing generic context, and
    ADK makes at invocation start: ``parent_trace_id`` is the enclosing trace's
    id, on every trace the run produced, and the enclosing trace itself reached
    the wire for it to point at.
    """
    item, title = "C16", "parent_link"
    phase = obs.phases["nested"]
    if not phase.ran:
        return _fail(
            item, title,
            f"the nested phase did not run ({phase.na_reason}) — there is no "
            f"enclosed run to grade",
        )
    if not phase.enclosing_trace_ids:
        return _fail(
            item, title,
            "the harness recorded no enclosing trace for the nested phase — a "
            "harness defect, not the adapter's: there is nothing to link against",
        )
    parent = phase.enclosing_trace_ids[0]
    runs = _nested_runs(phase)
    if not runs:
        return _fail(
            item, title,
            f"the run inside decimalai.start_trace() {parent} had shipped no trace of "
            f"its own by the time decimalai.flush() returned — there is nothing to "
            f"link (no trace at all, or one still queued where flush() does not reach)",
        )
    problems: List[str] = []
    if parent not in {str(t.get("id")) for t in phase.attempted}:
        problems.append(
            f"the enclosing decimalai.start_trace() trace {parent} never reached the "
            f"wire, so a link would point at nothing the platform holds"
        )
    for t in runs:
        got = t.get("parent_trace_id")
        if got != parent:
            problems.append(
                f"trace {t.get('id')} ran inside decimalai.start_trace() {parent} and "
                f"shipped parent_trace_id={got!r}. The router stamps a delivery onto "
                f"the enclosing trace too, and the platform credits it once only for "
                f"a LINKED child (public_skill_usage.suppress_wrapper_duplicates) — "
                f"unlinked, every delivery is credited twice"
            )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"{len(runs)} run trace(s) filed under the enclosing trace {parent}",
    )


# ── tool results (C17) ───────────────────────────────────────────────────────
#
# A ToolCallRecord's `status` defaults to SUCCESS. So an adapter that writes the
# model's tool request down and never attaches what the tool returned ships a
# record that says "this call succeeded" and carries nothing — and every reader
# downstream (the trace view, replay, SFT export, an eval of the tool step)
# reads that as "the tool returned nothing". The ADK adapter did exactly this
# for every tool call until the 2026-10-13 audit.
#
# The honest alternative exists and is graded as honest: an adapter that only
# SEES the request (the OTel rail reads it off the model span, and the tool
# runs where no hook of ours can see it) records it as `running` — requested,
# not observed — and C17 does not ask it for a result it never had.

#: Statuses that claim the call finished. Only SUCCESS is held to "carries what
#: the tool returned": an ERROR record may carry the error or nothing.
_DONE_TOOL_STATUSES = ("success",)


def _tools_without_a_step(trace: Dict[str, Any], phase: Phase) -> List[str]:
    """The calls of ``trace`` whose result the model was given back, without one step each.

    Where nothing of ours sees the tool run (a hand-written loop), the model's next
    request still carries what it returned. So the call is finished, and it is a step.
    """
    shown = _rendered_text(trace)
    steps = [s.get("name") for s in _tool_spans(trace)]
    problems: List[str] = []
    for name in sorted({c.tool_name for c in phase.ctxs if c.tool_sentinel in shown}):
        asked = [e for e in _tool_call_entries(trace) if e.get("tool_name") == name]
        unfinished = [e.get("status") for e in asked if e.get("status") not in ("success", "error")]
        if unfinished:
            problems.append(
                f"[{phase.name}] the model was given back what {name} returned, and the "
                f"call is recorded as {unfinished[0]!r}: a tool that ran reads as one "
                f"still running"
            )
        if asked and steps.count(name) != len(asked):
            problems.append(
                f"[{phase.name}] {name} was called {len(asked)} time(s) and the run has "
                f"{steps.count(name)} step(s) for it (its tool steps: {steps})"
            )
    return problems


def c17_tool_result(obs: Observation) -> Result:
    """A finished tool call carries what the tool returned, and is one step of its run."""
    item, title = "C17", "tool_result"
    problems: List[str] = []
    done = 0
    requested = 0
    for phase in _ran_phases(obs):
        tool_names = {c.tool_name for c in phase.ctxs}
        tool_texts = [c.tool_sentinel for c in phase.ctxs]
        for t in phase.attempted:
            problems += _tools_without_a_step(t, phase)
            for i, call in enumerate(t.get("llm_calls") or []):
                for j, entry in enumerate(call.get("tool_calls") or []):
                    if not isinstance(entry, dict):
                        continue
                    status = str(entry.get("status") or "").lower()
                    if status not in _DONE_TOOL_STATUSES:
                        requested += 1
                        continue
                    done += 1
                    name = entry.get("tool_name")
                    where = f"[{phase.name}] llm_calls[{i}].tool_calls[{j}] ({name})"
                    result = entry.get("result")
                    if isinstance(result, str):
                        text = result
                    elif isinstance(result, (dict, list, tuple)):
                        text = _flat(result)
                    else:  # None, or a bare number / bool a tool returned
                        text = "" if result is None else str(result)
                    if result is None or not text.strip():
                        problems.append(
                            f"{where} is recorded as status={status!r} and carries "
                            f"result={result!r}. A finished call with no result reads, "
                            f"everywhere downstream, as a tool that returned nothing — "
                            f"record what the tool returned, or record the call as "
                            f"requested (status=running) if the adapter never saw it run"
                        )
                    elif name in tool_names and not any(s in text for s in tool_texts):
                        problems.append(
                            f"{where} is recorded as done, but its result is not what "
                            f"the tool returned (the tool's output carries "
                            f"{tool_texts[0]!r}; the record carries {text[:120]!r})"
                        )
    if problems:
        return _fail(item, title, _summarize(problems))
    if not done:
        return _pass(
            item, title,
            f"no tool call is recorded as done ({requested} recorded as requested "
            f"only, which claims no result) — nothing here asserts a result the "
            f"trace does not carry",
        )
    return _pass(
        item, title,
        f"{done} tool call(s) recorded as done, each carrying what its tool "
        f"returned ({requested} recorded as requested only)",
    )


# ── routing on the wire: which agent, which turn (C18, C19) ──────────────────


def _routing_requests(obs: Observation) -> Dict[str, Dict[str, Any]]:
    """routing_id -> how the router was asked for it, across every phase.

    Read off the probe's own log of the request that MINTED the id: the
    ``agent_name`` the SDK sent (POST /route body, GET /menu query string —
    ``None`` when it sent none), the query, and the phase. Whatever a trace says
    about its routing is compared with this, never with itself.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for phase in obs.phases.values():
        for r in phase.requests:
            if not r.accepted:
                continue
            if r.method == "POST" and r.path.endswith("/skills/route"):
                sent = r.body if isinstance(r.body, dict) else {}
                agent = sent.get("agent_name")
                query = sent.get("query")
            elif r.method == "GET" and r.path.endswith("/skills/menu"):
                agent = (r.query.get("agent_name") or [None])[0]
                query = None
            else:
                continue
            rid = (r.response or {}).get("routing_id") if isinstance(r.response, dict) else None
            if rid:
                out[str(rid)] = {"agent_name": agent, "query": query, "phase": phase.name}
    return out


def c18_routed_as_traced(obs: Observation) -> Result:
    """The agent a run is ROUTED for is the agent its trace is FILED under.

    Routing is agent-scoped on the platform: an agent's own assignments, its
    version pins and its restricted skills are offered only to a routing call
    that names it. A run traced as ``support`` and routed as nobody (or as the
    variable name a framework inferred, or as whichever agent the process
    installed first) is shown none of ``support``'s skills, while every trace
    says the router was consulted — and nothing errors anywhere.

    Graded on every phase that routed, plus one that exists for it: ``unnamed``,
    the rail on an agent the framework does not name the DecimalAI way.
    """
    item, title = "C18", "routed_as_traced"
    unnamed = obs.phases.get("unnamed")
    if unnamed is None or not unnamed.ran:
        reason = unnamed.na_reason if unnamed is not None else "no such phase"
        return _fail(
            item, title,
            f"the unnamed phase did not run ({reason}) — the case this item exists "
            f"for was never exercised",
        )
    minted = _routing_requests(obs)
    problems: List[str] = []
    checked = 0
    unnamed_checked = 0
    for phase in _ran_phases(obs):
        for t in phase.attempted:
            rid = t.get("routing_id")
            if not rid:
                continue
            asked = minted.get(str(rid))
            if asked is None:
                continue  # minted nowhere on this rail: C8's provenance problem
            checked += 1
            if phase.name == "unnamed":
                unnamed_checked += 1
            filed, routed = t.get("agent_name"), asked["agent_name"]
            if routed != filed:
                offered = (
                    "the org-wide skill set" if routed is None
                    else f"the skills of agent {routed!r}"
                )
                problems.append(
                    f"[{phase.name}] the trace is filed under agent {filed!r}, and its "
                    f"routing_id {rid} was minted by a routing call that named "
                    f"{'NO agent' if routed is None else repr(routed)} — so the run was "
                    f"offered {offered}, not the skills of agent {filed!r}: its "
                    f"assignments, version pins and restricted skills never reached it"
                )
    if not unnamed_checked:
        problems.append(
            "the unnamed run shipped no trace carrying a routing_id the router "
            "minted — the rail on an agent the framework does not name was not "
            "routed at all (or its trace never reached the wire)"
        )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"{checked} routed trace(s) across {len({p.name for p in _ran_phases(obs)})} "
        f"phases, each filed under the agent its routing call named — the unnamed "
        f"run's included",
    )


def c19_conversation_routed(obs: Observation) -> Result:
    """Every turn of a conversation is routed — on THAT turn's message.

    The router answers a turn with the skills for what the user just asked. An
    adapter that routes only the first request of a conversation (Pydantic AI's
    ``@agent.system_prompt`` is not rebuilt when ``message_history`` is passed)
    gives turn two turn one's menu, files no routing decision for it, and ships
    a trace with no routing_id — so turn two contributes nothing to skill
    effectiveness and is served skills for a question nobody is asking anymore.
    """
    item, title = "C19", "conversation_routed"
    phase = obs.phases.get("conversation")
    if phase is None or not phase.ran:
        reason = phase.na_reason if phase is not None else "no such phase"
        return _fail(item, title, f"the conversation phase did not run ({reason})")
    if len(phase.ctxs) != 2:
        return _fail(
            item, title,
            f"the conversation phase was handed {len(phase.ctxs)} turn(s), not 2 — "
            f"a harness defect, not the adapter's",
        )
    first, second = phase.ctxs
    turns = (
        (1, first, [
            t for t in phase.attempted
            if first.prompt_sentinel in _rendered_text(t)
            and second.prompt_sentinel not in _rendered_text(t)
        ]),
        (2, second, [
            t for t in phase.attempted if second.prompt_sentinel in _rendered_text(t)
        ]),
    )
    routes = sum(
        1 for r in phase.requests
        if r.accepted and (
            (r.method == "POST" and r.path.endswith("/skills/route"))
            or (r.method == "GET" and r.path.endswith("/skills/menu"))
        )
    )
    problems: List[str] = []
    if phase.exception is not None:
        problems.append(f"the conversation raised {phase.exception}")
    rids: Dict[int, set] = {}
    for number, ctx, traces in turns:
        if not traces:
            problems.append(
                f"turn {number} shipped no trace carrying its own message "
                f"({ctx.prompt_sentinel!r}) — there is nothing to grade its routing on"
            )
            continue
        for t in traces:
            rid = t.get("routing_id")
            if not rid:
                problems.append(
                    f"turn {number}'s trace carries no routing_id: "
                    + (
                        "the second turn of the conversation was never routed — it "
                        "was shown the first turn's menu, if any, and files no "
                        "routing decision"
                        if number == 2 else "the conversation's first turn was not routed"
                    )
                )
                continue
            rids.setdefault(number, set()).add(str(rid))
            query = obs.probe.routing_queries.get(str(rid))
            if query is None:
                problems.append(
                    f"turn {number}'s routing_id {rid} was minted without a query "
                    f"(the full menu, or by no routing call on this rail) — the turn "
                    f"was not routed on its own message"
                )
            elif ctx.prompt_sentinel not in query or (
                number == 1 and second.prompt_sentinel in query
            ):
                problems.append(
                    f"turn {number} reports routing_id {rid}, which the router minted "
                    f"for the query {query[:100]!r} — not turn {number}'s own message "
                    f"({ctx.prompt_sentinel!r})"
                )
    shared = rids.get(1, set()) & rids.get(2, set())
    if shared:
        problems.append(
            f"both turns report routing_id(s) {sorted(shared)} — one routing "
            f"decision counted against two turns"
        )
    if routes < 2:
        problems.append(
            f"the router was called {routes} time(s) for a two-turn conversation"
        )
    named_by = obs.driver.conversation_named_by
    sessions = {t.get("session_id") for _, _, traces in turns for t in traces}
    if named_by and (len(sessions) != 1 or not all(sessions)):
        problems.append(
            f"the program named the conversation ({named_by}) and its two turns are "
            f"filed under session_id(s) {sorted(map(str, sessions))}: nothing says "
            f"they are one chat"
        )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"both turns routed on their own message: {routes} routing call(s), turn 1 "
        f"{sorted(rids.get(1, ()))}, turn 2 {sorted(rids.get(2, ()))}"
        + (f"; both under the session {named_by} names" if named_by else ""),
    )


# ── the shape axis (S1) ──────────────────────────────────────────────────────
#
# C1–C19 grade each framework's main documented snippet. A framework usually
# documents more than one way in, and the 2026-10-13 integration audit found the
# OTHER ways broken while the main one was green: ADK's `Runner(app=App(...))`
# raised at construction after the global install, OpenAI Agents' SandboxAgent
# was never routed, `init(openai_agents=True)` then `instrument()` sent every run
# twice, Anthropic's `messages.stream()` got no skills. Each driver names the
# second shapes it knows (`drivers.Shape`), each runs as its own phase, and this
# grades each one against the run contract. Like D1 and J1 it is an axis rather
# than an entry in ITEMS: its cells are (driver, shape) pairs, and a driver with
# no second shape has no cell rather than an N/A.

SHAPE_ITEM = "S1"


def grade_shape(obs: Observation, shape_name: str) -> Result:
    """A second documented shape constructs, runs, traces once with its answer and tokens, and is routed."""
    from .harness import shape_phase

    item, title = f"{SHAPE_ITEM}[{shape_name}]", "entry_shape"
    shape = next((s for s in obs.driver.shapes if s.name == shape_name), None)
    if shape is None:
        return _fail(item, title, f"{obs.driver.name} declares no shape {shape_name!r}")
    phase = obs.phases.get(shape_phase(shape_name))
    if phase is None or not phase.ran:
        reason = phase.na_reason if phase is not None else "no such phase"
        return _fail(item, title, f"the {shape_name} phase did not run ({reason})")

    problems: List[str] = []
    if phase.exception is not None:
        problems.append(
            f"{shape.doc} — raised {phase.exception}. A documented way to build or "
            f"start a run that raises under DecimalAI is a crash the user's own "
            f"code never had"
        )
    traces = phase.attempted
    minted = _routing_requests(obs)
    expected = {c.agent_name for c in phase.ctxs}
    strays = sorted({str(t.get("agent_name")) for t in traces} - expected)
    if strays:
        problems.append(
            f"{len(traces)} trace(s) on the wire, some filed under {strays}, which "
            f"no run of this shape asked for (asked: {sorted(expected)})"
        )
    offered_by_probe = sorted(s["name"] for s in obs.probe.skills)
    for ctx in phase.ctxs:
        mine = [t for t in traces if t.get("agent_name") == ctx.agent_name]
        if len(mine) != 1:
            problems.append(
                f"the run for {ctx.agent_name!r} shipped {len(mine)} trace(s); one run "
                f"is one trace (0 = the run is invisible, more = every run is counted "
                f"{len(mine)} times, with the skill telemetry on at most one copy)"
            )
        problems += _calls_without_the_question(mine, ctx)
        for t in mine:
            answer = t.get("final_output") or t.get("final_output_preview") or ""
            if ctx.reply_sentinel not in answer:
                problems.append(
                    f"the run for {ctx.agent_name!r} answered {ctx.reply_sentinel!r} and "
                    f"its trace says {answer[:80]!r}"
                )
            uncounted = [i for i, call in enumerate(t.get("llm_calls") or []) if not (
                call.get("input_tokens") and call.get("output_tokens"))]
            if uncounted or not t.get("llm_calls"):
                problems.append(
                    f"the run for {ctx.agent_name!r} has no token counts on model call(s) "
                    f"{uncounted} of {len(t.get('llm_calls') or [])}, so it costs nothing"
                )
            if shape.tool_fails:
                tried = [s for s in _tool_spans(t) if s.get("name") == ctx.tool_name]
                tried += [e for e in _tool_call_entries(t) if e.get("tool_name") == ctx.tool_name]
                read_as = [each.get("status") for each in tried]
                if not tried or set(read_as) != {"error"} or t.get("status") != "success":
                    problems.append(
                        f"the tool of {ctx.agent_name!r} failed, the model was told and answered: "
                        f"the tool's step and call read {read_as} and the run {t.get('status')!r}. "
                        f"A tool that breaks on every run then looks fine, or a run that "
                        f"answered looks broken"
                    )
        if not shape.routed:
            continue
        for t in mine:
            rid = t.get("routing_id")
            asked = minted.get(str(rid)) if rid else None
            if not rid:
                problems.append(
                    f"the run for {ctx.agent_name!r} ran with the skills rail on and "
                    f"its trace carries no routing_id — this shape was never routed"
                )
                continue
            if asked is None or asked["phase"] != phase.name:
                problems.append(
                    f"the run for {ctx.agent_name!r} reports routing_id {rid}, which no "
                    f"routing call of this run minted"
                )
            elif asked["query"] is not None and ctx.prompt_sentinel not in asked["query"]:
                problems.append(
                    f"the run for {ctx.agent_name!r} reports routing_id {rid}, minted "
                    f"for another run's query ({asked['query'][:80]!r})"
                )
            recorded = sorted(set(t.get("skills_offered_in_prompt") or []))
            if recorded != offered_by_probe:
                problems.append(
                    f"the run for {ctx.agent_name!r} records skills_offered_in_prompt="
                    f"{recorded}, but the router offered {offered_by_probe}"
                )
            shown = _rendered_text(t)
            missing = [n for n in recorded if n not in shown]
            if missing:
                problems.append(
                    f"the run for {ctx.agent_name!r} claims to have offered {missing}, "
                    f"and those names are not in what the model was shown"
                )
    if problems:
        return _fail(item, title, _summarize(problems))
    routed = " and routed (its own routing_id, the offered menu in the prompt)" if shape.routed else ""
    return _pass(
        item, title,
        f"{shape.doc}: {len(phase.ctxs)} run(s), one accepted trace each under the "
        f"agent asked for{routed}",
    )


# ── the delivery axis (D1) ───────────────────────────────────────────────────
#
# C14 asks "did a body reach the model AT ALL?". This asks the next question:
# "does THIS channel carry it, ON ITS OWN?" — because the defect that started all
# of this was channel arithmetic, not a single broken channel. langchain had
# `inject_skill_body` False AND no `load_skill` tool: each half was defensible on
# its own and the sum was zero. C14 catches the sum being zero. D1 catches one
# half being zero, which is where the sum goes wrong next.
#
# It is graded on a SEPARATE observation per (driver, mode), captured in a child
# process whose environment switched the other channel OFF — so every cell is
# also a kill-switch test: the OFF channel must really be off. See delivery.py.
#
# Deliberately NOT in ITEMS. The per-driver matrix grades each adapter in its own
# resolved default mode; adding a 17th column there would grade the same default
# twice and vary nothing.

DELIVERY_ITEM = "D1"


def _delivery_channels(trace: Dict[str, Any], sentinel: str) -> set:
    """Which channel(s) put ``sentinel`` in front of the model in this trace.

    Two channels, told apart by WHO spoke — the same distinction C13 rests on:

    * ``prompt`` — the body is in a system/developer message, or in a
      ``rendered_input`` that carried no role at all. That is the router pasting
      it in.
    * ``tool``   — the body comes back under a tool/function role, or as the
      output of a tool span. That is the model having asked.

    A user or assistant message carrying the body is NEITHER: it is the user
    pasting it or the model quoting it back, and counting it would let a cell
    pass on a channel nobody switched on. Verified against real captures of all
    four rail adapters — every delivery lands as ``system`` or as ``tool``.
    """
    found: set = set()
    if not sentinel:
        return found
    for role, text in _role_messages(trace):
        if sentinel not in text:
            continue
        if role in _TOOL_RESULT_ROLES:
            found.add(TOOL_CHANNEL)
        elif role in ("system", "developer", UNSTRUCTURED_ROLE):
            found.add(PROMPT_CHANNEL)
    for span in _tool_spans(trace):
        if sentinel in _flat(span.get("output_preview")):
            found.add(TOOL_CHANNEL)
    return found


def _mode_env_text(mode: str) -> str:
    env = MODE_ENV.get(mode, {})
    return " ".join(f"{k}={v}" for k, v in sorted(env.items()))


def _grade_framework_limit(obs: Observation, mode: str, limit: Any) -> Result:
    """A declared framework limit must PROVE itself on this run.

    ``Capabilities.__post_init__`` enforces that a reason exists, never that it
    is true — which is how C13b came to be N/A on langchain by a reason that was
    the defect, stated correctly. So an N/A here is not granted for being
    declared: the driver ASKS the adapter for the mode, and the adapter has to
    refuse out loud, in this process, on this run. If the adapter ever grows the
    capability the refusal stops being emitted and the excuse stops being
    accepted — the N/A goes red rather than outliving the limit.
    """
    item, title = f"{DELIVERY_ITEM}[{mode}]", "delivery_channel"
    phase = obs.phase("skills")
    said = [line for line in phase.logs if limit.refusal_marker in line]
    if not said:
        return _fail(
            item, title,
            f"{obs.driver.name} declares the {mode} channel a FRAMEWORK limit, but "
            f"the adapter never said so on this run: nothing in the captured "
            f"warnings contains {limit.refusal_marker!r}. Either the adapter grew "
            f"the capability (delete the delivery_limits entry and let the cell be "
            f"graded), or it stopped warning and now fails silently — which is the "
            f"defect, not the exemption. Captured warnings: "
            f"{_summarize(phase.logs) or 'none'}",
        )
    # The limit claims the channel does not exist. Prove it did not quietly work.
    bodies = {s["name"]: s.get("body", "") for s in obs.probe.skills}
    sentinels = {n: (body_sentinel(b) or _body_signature(b)) for n, b in bodies.items()}
    forbidden = MODE_CHANNELS[mode][0]
    leaked = sorted(
        name
        for t in phase.attempted
        for name, sig in sentinels.items()
        if forbidden in _delivery_channels(t, sig)
    )
    if leaked:
        return _fail(
            item, title,
            f"{obs.driver.name} declares the {mode} channel impossible and the "
            f"adapter printed its refusal — but the body of {leaked} reached the "
            f"model by that very channel anyway. One of the two is lying, and a "
            f"limit that is not true is worse than no limit: it is a permanent "
            f"exemption for a rung the adapter can actually climb.",
        )
    return Result(
        item, title, NA,
        f"{limit.reason} PROVEN ON THIS RUN: the adapter emitted "
        f"{limit.refusal_marker!r} when asked, and delivered zero bodies by the "
        f"{forbidden} channel.",
    )


def grade_delivery(obs: Observation) -> Result:
    """One body channel, on its own: does it deliver, and is the other one OFF?

    Reads ``obs.ctx.delivery_mode`` — stamped by the child that ran with the
    matching environment — so this function cannot be pointed at a capture taken
    under some other mode and asked to grade this one.
    """
    mode = obs.ctx.delivery_mode
    if mode == DELIVERY_DEFAULT:
        return _fail(
            DELIVERY_ITEM, "delivery_channel",
            "grade_delivery was handed a capture taken in the adapter's DEFAULT "
            "mode — that grades whichever channel the adapter felt like, which is "
            "the thing this axis exists to replace",
        )
    limit = obs.driver.capabilities.delivery_limit(mode)
    if limit is not None:
        return _grade_framework_limit(obs, mode, limit)

    item, title = f"{DELIVERY_ITEM}[{mode}]", "delivery_channel"
    required, forbidden = MODE_CHANNELS[mode]
    phase = obs.phase("skills")
    traces = phase.attempted
    if not traces:
        return _fail(
            item, title,
            f"the {mode} rail run produced no trace at all — the channel cannot be "
            f"graded because nothing reached the wire",
        )

    bodies = {s["name"]: s.get("body", "") for s in obs.probe.skills}
    sentinels = {n: (body_sentinel(b) or _body_signature(b)) for n, b in bodies.items()}

    delivered: List[str] = []
    leaked: List[str] = []
    for t in traces:
        for name, sig in sentinels.items():
            channels = _delivery_channels(t, sig)
            if required in channels:
                delivered.append(name)
            if forbidden in channels:
                leaked.append(name)

    # Both clauses are reported, not just the first. "the channel under test is
    # dead" and "the channel you switched off delivered anyway" are different
    # defects that can hold at once, and the second is what explains why the
    # adapter still looked healthy in its default mode.
    problems: List[str] = []
    if not delivered:
        problems.append(
            f"the {mode} channel delivered NOTHING across {len(traces)} rail run(s). "
            f"This process ran with {_mode_env_text(mode)}, so the {forbidden} "
            f"channel is switched off and {required} is the only one left — a menu "
            f"of skill titles the model has no mechanism to read, which is not a "
            f"degraded rail but a rail that cannot work. Both settings are public "
            f"SDK surface (init(inject_skill_body=...) / init(load_skill_tool=False)), "
            f"so this is a configuration a user can be in. Offered: {sorted(bodies)}; "
            f"skills_delivered on the wire: "
            f"{sorted({n for t in traces for n in (t.get('skills_delivered') or [])})}"
        )
    if leaked:
        problems.append(
            f"the {forbidden} channel is switched OFF for this run "
            f"({_mode_env_text(mode)}) and yet the body of {sorted(set(leaked))} "
            f"reached the model through it. A kill switch the SDK ignores is worse "
            f"than one it does not have: the caller believes they cut the token "
            f"cost / the tool surface, and they did not"
        )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"{len(delivered)} delivery/deliveries across {len(traces)} rail run(s) by "
        f"the {required} channel alone ({_mode_env_text(mode)}), and none by "
        f"{forbidden}",
    )


# ── J1: the journey ──────────────────────────────────────────────────────────
#
# Everything above grades ONE ADAPTER, handed a Ctx by a driver that already
# knows the agent, already holds the skills, and never runs the product's own
# entry point. This grades the path a user actually walks: an agent exists on the
# platform with a prompt and skills → `decimalai init` writes a file for it →
# that file runs → the skill's knowledge is in front of the model.
#
# Deliberately NOT in ITEMS. It is not per-adapter: it is per SCAFFOLDABLE
# FRAMEWORK, it takes a different capture (see journey.py), and keeping it its
# own item is the whole point — a journey break and an adapter break must not be
# reported as the same failure. On 2026-08-28 every adapter item was green while
# this path was broken end to end.

JOURNEY_ITEM = "J1"

#: The three calls `decimalai init <name>` makes, as (method, path suffix).
#: Read off `decimalai/cli/main.py::_scaffold_agent_file` — resolve the name
#: against the full list, fetch the skills, read the prompt.
_JOURNEY_INIT_CALLS: Tuple[Tuple[str, str], ...] = (
    ("GET", "/api/v1/agents"),
    ("GET", "/skills"),
    ("GET", "/prompt"),
)


def _journey_init_problems(capture: Any) -> List[str]:
    """What went wrong in the `decimalai init` half, if anything."""
    problems: List[str] = []
    if capture.init_returncode != 0:
        problems.append(
            f"`decimalai init {capture.agent_name} --framework {capture.framework}` "
            f"exited {capture.init_returncode}. stdout: {capture.init_stdout or 'none'} "
            f"stderr: {capture.init_stderr or 'none'}"
        )
    paths = [(r.method, r.path) for r in capture.init_phase.requests]
    for method, suffix in _JOURNEY_INIT_CALLS:
        if not any(m == method and p.endswith(suffix) for m, p in paths):
            problems.append(
                f"init never made its {method} …{suffix} call — the probe recorded "
                f"{paths or 'no requests at all'}. The command resolves the agent "
                f"against the full agent list, reads its skills and reads its "
                f"prompt; a journey that skipped one of those scaffolded against "
                f"something it did not look up"
            )
    refused = [
        f"{r.method} {r.path} -> {r.status}"
        for r in capture.init_phase.requests
        if not r.accepted
    ]
    if refused:
        problems.append(
            f"the probe refused an init request: {_summarize(refused)}. The probe "
            f"serves the shapes the backend serves, so a 4xx here is the SDK asking "
            f"for something production does not offer"
        )
    if not capture.file_written:
        problems.append(
            f"no file at {capture.out_path}. `decimalai init` is the step that turns "
            f"a dashboard agent into something runnable; if it wrote nothing there "
            f"is no journey"
        )
    elif not capture.file_source.strip():
        problems.append(f"{capture.out_path} was written but is empty")
    return problems


def grade_journey(capture: Any) -> Result:
    """Did the whole journey work — CLI to file to run to knowledge-in-context?

    Five clauses, in the order a user meets them. The last two are the ones no
    adapter item can stand in for:

    * the agent's stored PROMPT reached the model. The scaffold deliberately
      never writes the prompt text into the file, so this sentence can only be
      there because the generated file READ it at run time. A file that dropped
      its ``agent_config()`` call still runs, still traces and still delivers
      skills — and fails only here.
    * the skill's BODY sentinel reached the model. A menu row cannot contain it
      (menu rows are name + description), which is what tells "the skill was
      offered" apart from "the skill was readable" — the 2026-08-28 defect.

    Not asserted, and worth saying rather than implying: what the model DID with
    any of it. The model is a stub. That question needs a real one and belongs to
    the live end-to-end tier.
    """
    item, title = JOURNEY_ITEM, "journey"

    problems = _journey_init_problems(capture)
    if problems:
        return _fail(item, title, _summarize(problems))

    # ── the file ran at all ──────────────────────────────────
    if capture.run_returncode != 0:
        return _fail(
            item, title,
            f"the generated file exited {capture.run_returncode} — "
            f"`{' '.join(capture.run_command)}`. `decimalai init` reported success, "
            f"so this is a file the product wrote and the product cannot run. "
            f"stderr: {capture.run_stderr or 'none'} stdout: "
            f"{capture.run_stdout or 'none'}",
        )
    if capture.model_requests == 0:
        return _fail(
            item, title,
            "the generated file ran and exited 0 but never reached the model — the "
            "stub model server was handed zero requests. An agent file that makes "
            "no model call is the shape of the langchain template that emitted a "
            "bare chat model with no loop: it imports, it exits 0, and it answers "
            f"nothing. stdout: {capture.run_stdout or 'none'}",
        )
    if capture.answer_sentinel not in capture.run_stdout:
        return _fail(
            item, title,
            f"the generated file ran and called the model "
            f"{capture.model_requests} time(s), but its own output does not carry "
            f"the model's answer ({capture.answer_sentinel!r}). The file ends in "
            f"`print(run(...))`, so the answer not being on stdout means run() "
            f"returned something else — an empty string is what a tool-call turn "
            f"returns when nothing runs the loop. stdout: "
            f"{capture.run_stdout or 'none'}",
        )

    # ── it survives a model that calls a tool it does not define ──
    # The hostile second run. The template's contract is that run() returns a
    # string and a misbehaving model is a MESSAGE, not a crash: exit 0, no
    # traceback, and stdout carries either the model's answer (a framework whose
    # loop self-heals — pydantic-ai retries; langchain offers no tool, so the
    # branch is unreachable) or the template's own message naming the tool.
    if capture.unknown_tool and capture.unknown_returncode is not None:
        if capture.unknown_returncode != 0 or "Traceback" in capture.unknown_stderr:
            return _fail(
                item, title,
                f"handed a call to a tool the file does not define "
                f"({capture.unknown_tool!r}), the generated file exited "
                f"{capture.unknown_returncode} with a traceback instead of "
                f"answering — the fleet scaffold canary's 2026-09-04 red "
                f"(ModelBehaviorError: Tool kb_search not found). run() must "
                f"return a message, never raise. stderr: "
                f"{capture.unknown_stderr or 'none'}",
            )
        out = capture.unknown_stdout
        if capture.answer_sentinel not in out and capture.unknown_tool not in out:
            return _fail(
                item, title,
                f"handed a call to {capture.unknown_tool!r}, the generated file "
                f"exited 0 but printed neither the model's answer nor a message "
                f"naming the tool — the user sees a blank where run() should have "
                f"said what the prompt got wrong. stdout: {out or 'none'}",
            )

    # ── what was actually in front of the model ──────────────
    shown = capture.model_context
    problems = []
    if capture.prompt_sentinel not in shown:
        problems.append(
            f"the agent's stored system prompt never reached the model: the "
            f"platform holds a prompt containing {capture.prompt_sentinel!r} for "
            f"{capture.agent_name!r}, and none of the {capture.model_requests} "
            f"model request(s) carried it. The scaffold never copies the prompt "
            f"INTO the file (by design — a copy goes stale the moment somebody "
            f"edits it in the dashboard), so the only way it can arrive is the "
            f"generated file reading it at run time. This is the clause that "
            f"catches a file which runs perfectly and sends the agent no "
            f"instructions at all"
        )
    delivered = sorted(
        name for name, sentinel in capture.skill_sentinels.items()
        if sentinel and sentinel in shown
    )
    if not delivered:
        problems.append(
            f"no skill BODY reached the model. The agent holds "
            f"{sorted(capture.skill_sentinels)} on the platform and the file ran "
            f"and answered, but not one body sentinel is in the "
            f"{capture.model_requests} request(s) the model was handed — so the "
            f"model was shown a menu of titles it had no mechanism to read. That "
            f"is the 2026-08-28 defect exactly: `inject_skill_body` resolving "
            f"False on an adapter that registers no load_skill tool sums to zero "
            f"body channels, and every adapter contract item stays green"
        )
    # The last thing `decimalai init` prints is "The trace appears at → …". That
    # is a promise the command makes about the file it just wrote, so the journey
    # is where it is owed. Kept last and deliberately weak — "a trace naming this
    # agent left the file and the probe took it" — because C1/C2 own trace
    # correctness per adapter and this cell must not fail for their reasons.
    traced = [
        t for t in capture.run_phase.traces
        if t.get("agent_name") == capture.agent_name
    ]
    if not traced:
        problems.append(
            f"the run produced no accepted trace naming {capture.agent_name!r}. "
            f"`decimalai init` ends by printing 'The trace appears at → "
            f"/agents/{capture.agent_name}', so a file that runs and traces "
            f"nothing leaves the user staring at an empty page having done "
            f"everything right. Probe saw: "
            f"{[(r.method, r.path, r.status) for r in capture.run_phase.requests]}"
        )
    if problems:
        return _fail(item, title, _summarize(problems))
    return _pass(
        item, title,
        f"`decimalai init` → {capture.out_path} → ran → {capture.model_requests} "
        f"model call(s) carrying the agent's stored prompt and the body of "
        f"{delivered} → {len(traced)} trace(s) for {capture.agent_name}"
        + (
            f"; survives a call to an undefined tool ({capture.unknown_tool})"
            if capture.unknown_tool else ""
        ),
    )


# ── registry ─────────────────────────────────────────────────────────────────

#: In display order, which is by SUBJECT rather than by number: an item added
#: later sits beside the items it reads with. C17 (what a tool call carries)
#: follows C5 (the run's structure); C18 and C19 (routing: which agent, which
#: turn) follow C8 (the rail). The skills ladder (C13–C14) and then the caller's
#: side (C15–C16) still close the list.
ITEMS: Dict[str, Callable[[Observation], Result]] = {
    "C1": c1_emits,
    "C2": c2_ingest_valid,
    "C3": c3_llm_calls,
    "C4": c4_content,
    "C5": c5_structure,
    "C17": c17_tool_result,
    "C6": c6_identity,
    "C7": c7_manifest_stable,
    "C7b": c7b_manifest_no_fabrication,
    "C8": c8_skills_rail,
    "C18": c18_routed_as_traced,
    "C19": c19_conversation_routed,
    "C9": c9_isolation,
    "C10": c10_error_path,
    "C10b": c10b_error_question,
    "C11": c11_no_side_effects,
    "C12": c12_loud_failure,
    "C13": c13_skills_activation,
    "C13b": c13b_skills_activation_recorded,
    "C14": c14_skills_body_delivered,
    "C15": c15_invocation_observer,
    "C16": c16_parent_link,
}

#: Display order — dict order is insertion order, but be explicit.
ITEM_ORDER: List[str] = list(ITEMS)


def grade(item: str, obs: Observation) -> Result:
    """Grade one contract item, honouring the driver's N/A declarations."""
    reason = obs.driver.capabilities.na_reason(item)
    if reason:
        return Result(item, ITEMS[item].__name__.split("_", 1)[1], NA, reason)
    return ITEMS[item](obs)
