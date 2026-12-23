"""What a trace or a manifest keeps under ``init(send_text=False)``: its shape, never its text.

An app whose model calls carry private documents (a filing reader, a contract reviewer)
can still send DecimalAI the record of each run, so the agent's numbers, skill scores and
regression check work, as long as nothing a person or a model wrote is in it. These two
functions take a payload in its wire shape, just before it is sent, and return a copy
without that text. Applied at the send (``DecimalAIClient``), they cover every adapter
and manual tracing at once, and the in-process trace (what ``on_trace`` observers and
local evaluators read) keeps its text.

Kept: ids, names, timings, statuses, models and their settings, token counts and cost,
tool NAMES, skill names, versions and hashes, prompt versions and hashes, variable NAMES,
routing ids, scores and pass/fail, error codes, and the app's own ``session_metadata``.
Dropped: every message and completion (``rendered_input``, ``output``), every preview,
the final answer, tool inputs and outputs, error messages, the words in an answer's format
(``response_format``; its fields stay), span attributes other than
DecimalAI's own content-free run record (``decimal.*``), an evaluator's reason and
metadata, and each prompt's text in a manifest (its hash stays, which is what a manifest
diff compares when there is no text). In a manifest a tool keeps its name and the names and
types of its inputs, and the answer's format keeps its fields; what they say about themselves
goes, and a value written into them (an allowed value, a default) is a hash. A skill and a
guardrail lose their description, a policy its rules.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .schema.manifest import _hash_content

#: Trace fields that hold what a person or a model wrote.
_TRACE_TEXT = ("user_input_preview", "final_output_preview", "final_output", "error_message")
_SPAN_TEXT = ("input_preview", "output_preview")
_CALL_TEXT = ("rendered_input", "output")
#: Span attributes that stay: DecimalAI's own run record, content-free by construction
#: (``decimalai.otel._DECIMAL_RECORD_ATTRIBUTES``, the recovery events).
_KEPT_ATTRIBUTE_PREFIXES = ("decimal.", "decimalai.")
#: What an evaluator's score keeps: its reason and metadata can quote the answer.
_KEPT_SCORE_KEYS = ("name", "score", "passed", "category", "source", "eval_version", "evaluator",
                    "evaluator_name", "label", "id")
#: A prompt component's text in a manifest.
_PROMPT_TEXT_KEYS = ("content", "text_preview")
#: In a tool's inputs (a JSON schema): what holds more schemas by name, what holds one or a list of them, what
#: is a word of the schema language or a name, and what a person wrote but a change of should still show.
_SCHEMAS_BY_NAME = ("properties", "$defs", "definitions", "dependentSchemas")
_SCHEMAS = ("items", "prefixItems", "additionalItems", "additionalProperties", "unevaluatedProperties", "unevaluatedItems",
            "contains", "propertyNames", "anyOf", "oneOf", "allOf", "not", "if", "then", "else",
            "json_schema", "schema")      # the last two wrap the schema of an answer's format
_SCHEMA_WORDS = ("type", "format", "required", "$ref", "propertyOrdering", "name", "modalities")
_SCHEMA_VALUES = ("enum", "const", "default", "pattern")


def trace_without_text(payload: Dict[str, Any]) -> Dict[str, Any]:
    """A trace payload (``RunTrace`` as JSON) with no text in it. ``payload`` is not changed."""
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)
    for key in _TRACE_TEXT:
        if key in out:
            out[key] = None
    if isinstance(out.get("spans"), list):
        out["spans"] = [_span_without_text(span) for span in out["spans"]]
    if isinstance(out.get("llm_calls"), list):
        out["llm_calls"] = [_call_without_text(call) for call in out["llm_calls"]]
    if isinstance(out.get("eval_scores"), list):
        out["eval_scores"] = [
            {key: value for key, value in score.items() if key in _KEPT_SCORE_KEYS}
            if isinstance(score, dict) else score
            for score in out["eval_scores"]
        ]
    return out


def manifest_without_text(payload: Dict[str, Any]) -> Dict[str, Any]:
    """A manifest payload whose prompts keep their hash and lose their text, and whose tools keep their shape."""
    if not isinstance(payload, dict) or not isinstance(payload.get("components"), list):
        return payload
    out = dict(payload)
    components: List[Any] = []
    for component in out["components"]:
        if isinstance(component, dict) and isinstance(component.get("schema_json"), dict):
            component = {**component, "schema_json": _part_without_text(
                component.get("component_type"), component["schema_json"])}
        components.append(component)
    out["components"] = components
    return out


def _part_without_text(kind: Any, kept: Dict[str, Any]) -> Dict[str, Any]:
    if kind == "prompt":
        return {key: value for key, value in kept.items() if key not in _PROMPT_TEXT_KEYS}
    if kind == "output_schema":
        return _schema_without_text(kept)
    if kind == "behavioral_policy":
        return {key: value for key, value in kept.items() if key in ("policy_id", "policy_hash", "version")}
    kept = dict(kept)
    if kind in ("tool", "skill", "guardrail"):
        kept["description"] = None
    if isinstance(kept.get("annotations"), dict):
        kept["annotations"] = _schema_without_text(kept["annotations"])
    if "parameters" in kept and kind == "tool":
        kept["parameters"] = _schema_without_text(kept["parameters"])
    return kept


def _schema_without_text(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_schema_without_text(part) for part in schema]
    if not isinstance(schema, dict):
        return schema if isinstance(schema, bool) else None
    kept: Dict[str, Any] = {}
    for key, value in schema.items():
        if key in _SCHEMAS_BY_NAME and isinstance(value, dict):
            kept[key] = {name: _schema_without_text(part) for name, part in value.items()}
        elif key in _SCHEMAS:
            kept[key] = _schema_without_text(value)
        elif key in _SCHEMA_VALUES:
            kept[key] = [_hash_content(each) for each in value] if isinstance(value, list) else _hash_content(value)
        elif value is None or isinstance(value, (bool, int, float)) or (
                key in _SCHEMA_WORDS and not isinstance(value, dict)):
            kept[key] = value
    return kept


def _span_without_text(span: Any) -> Any:
    if not isinstance(span, dict):
        return span
    span = dict(span)
    for key in _SPAN_TEXT:
        if key in span:
            span[key] = None
    if isinstance(span.get("attributes"), dict):
        span["attributes"] = {
            key: value for key, value in span["attributes"].items()
            if isinstance(key, str) and key.startswith(_KEPT_ATTRIBUTE_PREFIXES)
        }
    return span


def _call_without_text(call: Any) -> Any:
    if not isinstance(call, dict):
        return call
    call = dict(call)
    for key in _CALL_TEXT:
        if key in call:
            call[key] = None
    if isinstance(call.get("response_format"), dict):
        call["response_format"] = _schema_without_text(call["response_format"])
    if isinstance(call.get("tool_calls"), list):
        call["tool_calls"] = [_tool_call_without_text(tool) for tool in call["tool_calls"]]
    return call


def _tool_call_without_text(tool: Any) -> Any:
    if not isinstance(tool, dict):
        return tool
    tool = dict(tool)
    if "args" in tool:
        tool["args"] = {}
    if "result" in tool:
        tool["result"] = None
    return tool
