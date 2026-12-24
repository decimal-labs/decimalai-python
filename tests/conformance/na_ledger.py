"""Every N/A and every skip this suite is allowed to emit, declared and counted.

Why a ledger
------------
An N/A is a hole in the matrix that reads like coverage. The suite already
refuses a SILENT one — ``Capabilities.__post_init__`` demands a reason, and the
reason is printed. What it never did was bound the SET: a reason is written once,
by whoever is adding the exemption, and after that nothing ever looks at the
total again. Twenty-four N/As can become thirty without a single line of the
suite going red, because each new one arrives with its own perfectly good
sentence.

That is not a hypothetical failure mode here. ``C13b`` was declared N/A on
langchain by a reason that was accurate, careful, and *was the defect* — "the
model has no way to ASK for a body, so the strongest rung observable here is
DELIVERED" describes, exactly, a rail that then delivered nothing. Prose cannot
distinguish a framework's limit from an adapter's choice, because both read the
same. A count can at least make the SET move visible in a diff.

So: every N/A the drivers can produce is enumerated here, the totals are stated
as numbers, and ``test_coverage.py`` fails if the computed set differs from this
one in either direction. Adding an exemption now costs a line in this file with
the flag that grants it — a place a reviewer is looking.

Why the skip half lives here too
--------------------------------
Same failure, one layer up. A skip is how a hole reaches the exit code as
success. ``pytest -q`` prints ``102 skipped`` and a green bar, and nobody reads
102. So a skip in this package must declare which KIND it is, and
:func:`skip_declared` turns an undeclared one into a failure at the cell that
tried to take it.
"""

from __future__ import annotations

from typing import Dict, NoReturn

import pytest

# ── capability N/As ──────────────────────────────────────────────────────────

#: ``"<driver>:<item>"`` -> the capability flag that grants the exemption.
#: Recomputed from the drivers by
#: ``test_coverage.test_every_capability_na_is_declared``, which fails on any
#: difference in either direction — an N/A that appears without a line here, and
#: a line here for an N/A that no longer happens (a stale exemption reads like
#: debt that has already been paid).
DECLARED_NA: Dict[str, str] = {
    # LangChain left here on 2026-10-22: its prompt-injection loader is gone, and
    # `decimalai.langchain.agent_config()`'s middleware gives the model a load_skill
    # tool, so C13b is graded on its pulls. (While the rail was injection only, the
    # model could not ASK for a body; C13 and C14 were graded all along, the
    # correction that came out of the 2026-08-28 defect.)
    # ADK left here on 2026-10-20 (decimalai 0.20): `decimalai.adk.agent_config()`
    # gives the agent a real load_skill tool, so C13b is graded on its pulls.
    # Anthropic left the same day (decimalai 0.23), for the same reason:
    # `decimalai.anthropic.agent_config()` gives each run a load_skill tool.
    # CrewAI moved here from `has_skills_rail` on 2026-10-08, when
    # decimalai/crewai.py gained a before_llm_call-hook rail. C8, C13 and C14 are
    # graded; the model still cannot ASK for a body (no load_skill tool), so
    # C13b has nothing to find.
    "crewai:C13b": "model_can_load_skill_bodies",
    # No skills rail at all: nothing was ever offered, so nothing can be routed,
    # delivered or activated. Cross-checked against the SDK's own ledger of
    # seamless frameworks — see
    # test_coverage.test_rail_declarations_match_the_scaffold_seam_ledger.
    "llamaindex:C8": "has_skills_rail",
    "llamaindex:C13": "has_skills_rail",
    "llamaindex:C13b": "has_skills_rail",
    "llamaindex:C14": "has_skills_rail",
    "generic-otel:C8": "has_skills_rail",
    "generic-otel:C13": "has_skills_rail",
    "generic-otel:C13b": "has_skills_rail",
    "generic-otel:C14": "has_skills_rail",
    # C18 (the agent routed for is the agent traced) and C19 (every
    # conversation turn routed) grade routing calls, and these three are never
    # routed. Added 2026-10-14 with the items; graded on all six rail drivers.
    "llamaindex:C18": "has_skills_rail",
    "llamaindex:C19": "has_skills_rail",
    "generic-otel:C18": "has_skills_rail",
    "generic-otel:C19": "has_skills_rail",
    # No run that emits a trace without a model call, so there is no degenerate
    # form for a manifest to be fabricated from.
    "crewai:C7b": "supports_degenerate",
    "pydantic-ai:C7b": "supports_degenerate",
    # No invocation observer: the adapter's instrument() takes no on_trace, so a
    # caller is never handed a run's trace (C15), and the parent link that makes
    # a handed-over trace safe to count (C16) is graded with it. Added
    # 2026-10-08 with the items. Unlike every line above, none of these is a
    # judgement: test_coverage.test_observer_declarations_match_the_adapter_signatures
    # reads has_invocation_observer off each adapter's signature, so the commit
    # that adds on_trace to one of them fails until its two lines are deleted
    # here and both items are graded. Two are rail adapters, and for them the
    # missing link is a live gap the reasons name: a run wrapped in
    # decimalai.start_trace() ships unlinked and a delivery is credited twice.
    # Anthropic's two came off on 2026-10-20 (decimalai 0.23): agent_config()
    # takes on_trace, so the observer and the parent link are graded.
    "openai-agents:C15": "has_invocation_observer",
    "openai-agents:C16": "has_invocation_observer",
    # The Agents SDK writes a request's input down once it is answered.
    "openai-agents:C10b": "failed_call_holds_its_input",
    "llamaindex:C15": "has_invocation_observer",
    "llamaindex:C16": "has_invocation_observer",
    "generic-otel:C15": "has_invocation_observer",
    "generic-otel:C16": "has_invocation_observer",
    "claude-agent-sdk:C15": "has_invocation_observer",
    "claude-agent-sdk:C16": "has_invocation_observer",
}

#: The number above, written down. Redundant with ``len(DECLARED_NA)`` on
#: purpose: the set comparison tells you WHICH exemption moved, and this tells a
#: reviewer skimming a diff THAT the total moved, on one line, without counting.
# Lowered 24 -> 21 on 2026-09-03: ADK's C8, C13 and C14 stopped being N/A
# and started being GRADED, because the adapter grew a real skills rail on
# 2026-08-29 and this suite had not noticed. A budget that only ever goes up
# is a ratchet on honesty; this is the direction it is supposed to move.
# Lowered 21 -> 18 on 2026-10-08, the same move for CrewAI: its rail shipped
# with this driver change on the same commit, so C8, C13 and C14 are graded.
# Raised 18 -> 30 on 2026-10-08 by two new ITEMS, not by new exemptions on old
# ones: C15/C16 went live graded on the three adapters that hand their caller a
# run (langchain, adk, crewai) and N/A on the six whose instrument() takes no
# on_trace — a set read off the SDK's signatures rather than declared here.
# Every one of the twelve comes off the day its adapter gains an observer.
# Raised 30 -> 36 on 2026-10-14 by two new ITEMS, C18 and C19, which grade
# routing and are N/A on exactly the three drivers that have no rail (the same
# three, by the same flag, as C8). C17 added none: every driver has tools.
# Lowered 36 -> 35 on 2026-10-20: ADK's C13b is graded, now that agent_config()
# gives the model a load_skill tool to pull a body with.
# Lowered 35 -> 32 on 2026-10-20: Anthropic's C13b, C15 and C16 are graded.
# `decimalai.anthropic.agent_config()` gives each run a load_skill tool and takes
# on_trace, where the removed instrument() patch had neither.
# Lowered 32 -> 31 on 2026-10-22: LangChain's C13b is graded, now that agent_config()'s
# middleware gives the model a load_skill tool.
# Lowered 31 -> 29 on 2026-10-23: Pydantic AI's C15 and C16 are graded. Its agent_config()
# takes on_trace and links a run under decimalai.start_trace(), now that its run span is
# DecimalAI's own root.
# Lowered 29 -> 23: Claude config now routes, delivers bodies through MCP and
# keeps conversation turns routed; the six old no-rail exemptions are removed.
# Raised 23 -> 24 on 2026-12-24 by a new ITEM: C10b, a failing run says what it was asked.
# Eleven drivers are graded on it.
NA_BUDGET = 24

# ── delivery-axis N/As ───────────────────────────────────────────────────────

#: ``"<driver>:<mode>"`` -> the adapter file whose refusal proves the limit.
#: Unlike the capability N/As above, each of these is re-proven at RUNTIME on
#: every run: the driver asks the adapter for the mode, and
#: ``contract._grade_framework_limit`` refuses the N/A unless the adapter emits
#: its documented refusal and delivers nothing by that channel.
DECLARED_DELIVERY_NA: Dict[str, str] = {
    # LangChain left here on 2026-10-22. Its invoke-layer patch observed one model call
    # and did not own the turn; `decimalai.langchain.agent_config()`'s middleware hands
    # create_agent's loop a load_skill tool.
    # Anthropic left here on 2026-10-20 (decimalai 0.23). The patched
    # `messages.create()` saw one provider request and never the caller's tool
    # loop; `decimalai.anthropic.agent_config()` hands the loop a load_skill tool
    # (`run.tools` for the Tool Runner, `run.tool_result(block)` for a hand-written one).
    # CrewAI's before_llm_call hook edits one call's messages and registers no
    # tool. CrewAI itself runs a tool loop, so this is the SEAM's limit, the same
    # kind langchain's invoke-layer patch and ADK's plugin hooks declare.
    "crewai:tool_loaded": "decimalai/crewai.py",
}

# Raised 2 -> 3 on 2026-09-03 when ADK's rail started being graded. The budget
# exists to stop this list growing quietly; a rail that is genuinely
# prompt-injection-only is the case it is FOR, and adk is the third such
# adapter alongside langchain and anthropic. It is not a licence to add a
# fourth without the same evidence: `contract._grade_framework_limit` still
# refuses the N/A unless the adapter emits its documented refusal on the run
# and delivers nothing by that channel.
# Raised 3 -> 4 on 2026-10-08 for crewai, the fourth prompt-injection-only rail,
# on that same evidence: the driver asks for the tool loop in the tool_loaded
# cell, and the N/A holds only while the adapter refuses on the run and no body
# arrives by a tool. A load_skill tool on the Agent would retire this line.
# Lowered 4 -> 3 on 2026-10-20: ADK's line retired. `decimalai.adk.agent_config()`
# gives the agent a load_skill tool, so its tool_loaded cell delivers and is graded.
# Lowered 3 -> 2 on 2026-10-20: Anthropic's line retired, the same move:
# `decimalai.anthropic.agent_config()` gives each run a load_skill tool.
# Lowered 2 -> 1 on 2026-10-22: LangChain's line retired, the same move:
# `decimalai.langchain.agent_config()`'s middleware gives each run a load_skill tool.
DELIVERY_NA_BUDGET = 1

# ── journey-axis N/As ────────────────────────────────────────────────────────

#: ``"<driver>:J1"`` -> which of ``decimalai/cli/scaffold.py``'s OWN ledgers
#: explains why ``decimalai init`` writes no file for this framework:
#:
#: * ``UNSCAFFOLDED_WITH_SEAM`` — the adapter can deliver skills, there is just
#:   no template yet. A journey cell appears the day one is written, and
#:   ``journey.journey_framework`` reads ``SUPPORTED_FRAMEWORKS`` directly, so
#:   nobody has to remember to add it.
#: * ``NO_PROMPT_SEAM`` — ``decimalai init`` REFUSES to scaffold it, in the
#:   product, because "a generated file would trace correctly and deliver NONE of
#:   this agent's skills — silently".
#:
#: Unlike the capability N/As, no line here is a judgement this suite makes. The
#: set is RECOMPUTED from the shipped scaffold ledger by
#: ``test_coverage.test_every_journey_na_is_declared_and_counted``, which fails
#: on any difference in either direction. Teaching `decimalai init` a new
#: framework therefore turns a skip into a graded cell on the same commit, and
#: leaves a line here that must be deleted.
DECLARED_JOURNEY_NA: Dict[str, str] = {
    # anthropic left this ledger on 2026-10-20 (decimalai 0.23): `decimalai init
    # --framework anthropic` writes a Tool Runner file (scaffold.py
    # `_render_anthropic`), and the journey stub speaks `POST /v1/messages`.
    "llamaindex:J1": "NO_PROMPT_SEAM",
    "claude-agent-sdk:J1": "UNSCAFFOLDED_WITH_SEAM",
    # Moved from NO_PROMPT_SEAM on 2026-10-08: the adapter delivers skills now,
    # but `decimalai init` has no CrewAI template yet.
    "crewai:J1": "UNSCAFFOLDED_WITH_SEAM",
    # adk left this ledger on 2026-09-05: the journey stub speaks Gemini's
    # `:generateContent` and the template shipped (scaffold.py `_render_adk`).
    "generic-otel:J1": "NO_PROMPT_SEAM",
}

#: The number above, written down — same reason as ``NA_BUDGET``. It should go
#: DOWN: every entry is a framework whose users get no scaffold today.
# Lowered 5 -> 4 on 2026-10-20: anthropic's J1 is graded, now that `decimalai
# init` has an anthropic template.
JOURNEY_NA_BUDGET = 4

# ── skips ────────────────────────────────────────────────────────────────────

#: Test functions allowed to skip on an ENVIRONMENT condition rather than a
#: declared N/A, each with the condition. These are the cases where skipping is
#: the honest answer — the thing being checked is genuinely not present on this
#: machine — and each already prints why. Enforced by
#: ``test_coverage.test_no_undeclared_skip_call_sites``: any other
#: ``pytest.skip`` in this package must go through :func:`skip_declared`.
ENVIRONMENT_SKIPS: Dict[str, str] = {
    "test_advertised_snapshot_matches_docs": (
        "the decimalai-docs repo is a sibling checkout most clones (and CI) lack; "
        "the two guards beside it do not skip and cover every in-repo way to add a "
        "framework"
    ),
    "test_backend_validator_has_not_drifted": (
        "the platform repo is a private sibling checkout; the port is checked "
        "wherever both repos are present"
    ),
    "test_probe_router_matches_the_platform": (
        "the platform repo is a private sibling checkout; the probe's routing "
        "answers are checked against its router wherever both repos are present"
    ),
    "test_no_driver_is_silently_unavailable": (
        "opt-in via DECIMAL_CONFORMANCE_REQUIRE_ALL=1 — a developer with only "
        "[dev] installed should get skips, not a red suite"
    ),
}

#: The kinds of skip a graded cell may take. Anything else is a defect.
SKIP_KINDS = ("na", "delivery_na", "journey_na", "unavailable")


def skip_declared(kind: str, key: str, reason: str) -> NoReturn:
    """Skip this cell — but only if the skip is one this suite has declared.

    ``kind``:

    * ``na``          — a capability N/A. Must be in :data:`DECLARED_NA`.
    * ``delivery_na`` — a delivery-axis framework limit. Must be in
      :data:`DECLARED_DELIVERY_NA`.
    * ``journey_na``  — a framework ``decimalai init`` writes no file for. Must
      be in :data:`DECLARED_JOURNEY_NA`, and the set is recomputed from the
      SDK's own scaffold ledger rather than trusted.
    * ``unavailable`` — the framework is not installed. Refused outright when
      ``DECIMAL_CONFORMANCE_REQUIRE_ALL=1`` says this environment was supposed
      to have it — i.e. the driver BELONGS to the current ``DECIMAL_TEST_ENV``
      (``environments.DRIVER_ENVS``). A driver that belongs only to the other
      environment skips, with a reason naming where it is graded.

    Anything else FAILS instead of skipping. A skip is how an ungraded cell
    reaches the exit code as success, and "102 skipped" next to a green bar is
    read by nobody.
    """
    import os

    if kind == "na":
        if key not in DECLARED_NA:
            pytest.fail(
                f"{key} was graded N/A but is not declared in "
                f"tests/conformance/na_ledger.py::DECLARED_NA.\n"
                f"  reason given: {reason}\n"
                f"An N/A is a hole in the matrix that reads like coverage. Add the "
                f"line (with the capability flag that grants it) and move "
                f"NA_BUDGET — deliberately, where a reviewer sees it — or, better, "
                f"fix the adapter so the item applies."
            )
    elif kind == "delivery_na":
        if key not in DECLARED_DELIVERY_NA:
            pytest.fail(
                f"{key} was graded N/A but is not declared in "
                f"tests/conformance/na_ledger.py::DECLARED_DELIVERY_NA.\n"
                f"  reason given: {reason}\n"
                f"A delivery channel a framework cannot do is a FRAMEWORK limit and "
                f"must be declared with a FrameworkLimit proof; a channel an "
                f"adapter merely did not implement is a defect, not an exemption."
            )
    elif kind == "journey_na":
        if key not in DECLARED_JOURNEY_NA:
            pytest.fail(
                f"{key} was graded N/A but is not declared in "
                f"tests/conformance/na_ledger.py::DECLARED_JOURNEY_NA.\n"
                f"  reason given: {reason}\n"
                f"A framework `decimalai init` will not scaffold has no journey to "
                f"walk — but that fact belongs to the SDK's scaffold ledger, not to "
                f"this suite. Add the line naming which ledger classifies it "
                f"(UNSCAFFOLDED_WITH_SEAM / NO_PROMPT_SEAM) and move "
                f"JOURNEY_NA_BUDGET, or better: write the template and delete the "
                f"exemption."
            )
    elif kind == "unavailable":
        from .environments import current_env, graded_elsewhere

        home = graded_elsewhere(key.partition(":")[0])
        if home is not None:
            # Belongs to the other test environment: not required here, and the
            # reason says where it IS graded, so the skip is never silent.
            reason = f"{reason} — graded in the {home} environment, not {current_env()!r}"
        elif os.environ.get("DECIMAL_CONFORMANCE_REQUIRE_ALL") == "1":
            pytest.fail(
                f"{key} cannot run because its framework is not installed, and "
                f"DECIMAL_CONFORMANCE_REQUIRE_ALL=1 says this environment "
                f"({current_env()!r}) was supposed to have it.\n  {reason}"
            )
    else:
        pytest.fail(
            f"skip_declared({kind!r}) — unknown skip kind. Known: "
            f"{', '.join(SKIP_KINDS)}. A skip nobody classified is a hole nobody "
            f"is counting."
        )
    pytest.skip(reason)
