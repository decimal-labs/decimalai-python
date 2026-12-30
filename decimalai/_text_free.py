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
routing ids, scores and pass/fail, error codes, and the app's own ``session_metadata`` and
``session_id``. A session id read from a framework is hashed where the trace is sent
(``_client._outgoing_trace``): only the trace says whose it is.
Dropped: every message and completion (``rendered_input``, ``output``), every preview,
the final answer, tool inputs and outputs, error messages, the words in an answer's format
(``response_format``; its fields stay), span attributes other than
DecimalAI's own content-free run record (``decimal.*``), an evaluator's reason and
metadata, and each prompt's text in a manifest (its hash stays, which is what a manifest
diff compares when there is no text). In a manifest a tool keeps its name and the names and
types of its inputs, and the answer's format keeps its fields; what they say about themselves
goes, and a value written into them (an allowed value, a default) is a hash. A skill and a
guardrail lose their description, a policy its rules. Of the other parts, numbers, switches and
the names in ``_NAMES`` stay, and any other text is its hash, so that a change of it still shows.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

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
_SCHEMA_WORDS = ("type", "format", "$ref", "name", "modalities", "default_hash")
_FIELD_NAMES = ("required", "propertyOrdering")
_SCHEMA_LIMITS = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
                  "minItems", "maxItems", "minContains", "maxContains", "minProperties", "maxProperties")
_SCHEMA_VALUES = ("enum", "const", "pattern")
#: In the other parts of a manifest: the keys whose text is a name, an id or a word of a fixed list.
_NAMES = {
    "prompt": ("version", "hash"),
    "tool": ("stability", "input_schema_hash", "output_schema_hash"),
    "model": ("model", "model_name", "name", "provider", "reasoning_effort", "verbosity", "service_tier"),
    "workflow": ("name", "id", "type", "nodes", "edges", "source", "target", "from", "to", "entry_point"),
    "skill": ("stability",),
    "guardrail": ("kind", "scope"),
    "context_config": ("source", "index_name", "policy"),
    "environment": ("deployment_id", "region", "infra_image_hash"),
}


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
    """A manifest payload with no text in it: names, shapes, settings and hashes. ``payload`` is not changed."""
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
    if out.get("agent_models_json"):
        out["agent_models_json"] = _hashed(out["agent_models_json"], _NAMES["model"], "model")
    return out


def _part_without_text(kind: Any, kept: Dict[str, Any]) -> Dict[str, Any]:
    if kind == "output_schema":
        return _schema_without_text(kept)
    if kind == "behavioral_policy":
        return {key: value for key, value in kept.items() if key in ("policy_id", "policy_hash", "version") and _is_a_name(value)}
    if kind == "prompt":
        kept = {key: value for key, value in kept.items() if key not in _PROMPT_TEXT_KEYS}
    out = _hashed(kept, _NAMES.get(kind, ()))
    if kind in ("tool", "skill", "guardrail"):
        out["description"] = None
    if isinstance(kept.get("annotations"), dict):
        out["annotations"] = {key: value for key, value in kept["annotations"].items() if isinstance(value, bool)}
    if "parameters" in kept and kind == "tool":
        out["parameters"] = _schema_without_text(kept["parameters"])
    return out


def _is_a_name(value: Any) -> bool:
    """Whether a text can be a name, an id or a word of a fixed list: prose has spaces in it."""
    return isinstance(value, str) and len(value) <= 128 and not re.search(r"\s", value)


def _hashed(value: Any, names: Tuple[str, ...], key: Any = None) -> Any:
    """``value`` with a hash for every text in it, but for the names under ``names``."""
    if isinstance(value, dict):
        return {name if _is_a_name(name) else _hash_content(name): _hashed(part, names, name) for name, part in value.items()}
    if isinstance(value, list):
        return [_hashed(part, names, key) for part in value]
    return _hash_content(value) if isinstance(value, str) and not (key in names and _is_a_name(value)) else value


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
        elif key in _FIELD_NAMES and isinstance(value, list):
            fields = schema.get("properties")
            kept[key] = [name for name in value if isinstance(fields, dict) and isinstance(name, str) and name in fields]
        elif key == "default":  # never as a value: Repair fills a new field of older runs with it
            kept["default_hash"] = _hash_content(value)
        elif key in _SCHEMA_VALUES:
            kept[key] = [_hash_content(each) for each in value] if isinstance(value, list) else _hash_content(value)
        elif key in _SCHEMA_WORDS:
            kept[key] = _hashed(value, _SCHEMA_WORDS, key)
        elif value is None or isinstance(value, bool) or (key in _SCHEMA_LIMITS and isinstance(value, (int, float))):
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
