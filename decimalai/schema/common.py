"""Shared enums and base types for the DecimalAI SDK."""

from __future__ import annotations

import os
from enum import Enum


class SpanType(str, Enum):
    """Type of span in a trace."""
    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    ROUTER = "router"
    JUDGE = "judge"
    HANDOFF = "handoff"        # Agent-to-agent transfer
    GUARDRAIL = "guardrail"    # Validation / safety check
    MEMORY = "memory"          # Memory read / write
    PLANNING = "planning"      # Agent planning step
    OTHER = "other"


class Status(str, Enum):
    """Execution status."""
    SUCCESS = "success"
    ERROR = "error"
    PARTIAL = "partial"
    RUNNING = "running"


class SourceType(str, Enum):
    """How this trace was generated."""
    PRODUCTION = "production"
    REPLAYED = "replayed"
    SYNTHETIC = "synthetic"
    DISTILLATION = "distillation"
    MANUAL = "manual"
    #: A run made while a pull request or a commit is checked, see :func:`source_of_a_run`.
    TEST = "test"
    #: An evaluation run (decimalai.evaluate(), an override block): its own prompt version or
    #: skill list, kept out of the agent's own numbers.
    EVALUATION = "evaluation"


def source_of_a_run() -> SourceType:
    """What a run recorded in this process is: a test in CI, else production.

    DecimalAI leaves test runs out of an agent's numbers and alarms once the agent has real ones.
    GitHub Actions, GitLab, CircleCI, Travis, Buildkite and Bitbucket set ``CI``. A job that is the
    real thing, such as an agent run on a schedule by GitHub Actions, sets ``CI=false`` for its step.
    """
    in_ci = os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no", "off")
    return SourceType.TEST if in_ci else SourceType.PRODUCTION


class CallRole(str, Enum):
    """Role of an LLM call within the agent."""
    PLANNER = "planner"
    RESPONDER = "responder"
    SUBAGENT = "subagent"
    JUDGE = "judge"
    ROUTER = "router"
    OTHER = "other"


class FinishReason(str, Enum):
    """Why the LLM stopped generating."""
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"
