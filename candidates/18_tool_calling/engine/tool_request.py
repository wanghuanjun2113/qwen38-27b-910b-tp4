"""OpenAI Chat Completions tools -> Qwen template, scoped to one request."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("tool names must be 1..64 letters, digits, '_' or '-'")
    return value


def _json(value):
    try:
        text = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        text.encode("utf-8")
        return text
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid JSON in tool data") from exc


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate keys in tool arguments")
    return result


def json_load(text):
    """Strict single JSON value, including finite numbers and unique keys."""
    try:
        value = json.loads(text, object_pairs_hook=_unique)
        _json(value)
        return value
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid JSON tool arguments") from exc


def _spec(item):
    kind = item.get("type") if isinstance(item, dict) else None
    if kind not in ("function", "custom") or not isinstance(item.get(kind), dict):
        raise ValueError("expected a function or custom tool")
    data = item[kind]
    return kind, _name(data.get("name")), data


def _history(messages):
    # The pinned template pairs tool responses by position. Resolve IDs before
    # rendering, including when parallel workers complete in reverse order.
    result, pending, seen = [], {}, set()
    missing = 0
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("invalid message")
        calls = m.get("tool_calls")
        if m.get("role") == "tool":
            key = m.get("tool_call_id")
            if (
                not isinstance(key, str)
                or key not in pending
                or pending[key] is not None
            ):
                raise ValueError("unmatched or duplicate tool_call_id")
            if calls is not None or not isinstance(m.get("content"), (str, list)):
                raise ValueError("invalid tool response")
            pending[key] = m
            missing -= 1
            if not missing:
                result.extend(pending.values())
                pending.clear()
            continue
        if pending:
            raise ValueError("missing tool responses")
        if "tool_call_id" in m:
            raise ValueError("tool_call_id requires role=tool")
        if calls is not None:
            if m.get("role") != "assistant" or not isinstance(calls, list):
                raise ValueError("tool_calls requires an assistant message and a list")
            normalized = []
            for call in calls:
                kind, name, fn = _spec(call)
                key = call.get("id")
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError("expected a unique tool call id")
                seen.add(key)
                pending[key] = None
                missing += 1
                if kind == "custom":
                    if not isinstance(fn.get("input"), str):
                        raise ValueError("custom tool input must be a string")
                    args = {"input": fn["input"]}
                else:
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        args = json_load(args)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be an object")
                _json(args)
                normalized.append(
                    {
                        "id": key,
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                )
            m = dict(m, tool_calls=normalized)
        result.append(m)
    if pending:
        raise ValueError("missing tool responses")
    return result


def _resolve(root, node):
    visited = set()
    while isinstance(node, dict) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
            raise ValueError("only local schema references are supported")
        if ref in visited:
            raise ValueError("circular schema reference")
        visited.add(ref)
        node = root
        for part in ref.split("/")[1:]:
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or key not in node:
                raise ValueError("unresolved schema reference")
            node = node[key]
    if not isinstance(node, (bool, dict)):
        raise ValueError("invalid tool schema reference")
    return node if isinstance(node, dict) else {}


def _guard(root, node, strict):
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        raise ValueError("invalid tool schema")
    # Restrict resolution to local JSON pointers. Never fetch schemas or change
    # the base URI or draft while walking an untrusted request.
    if {"$id", "$dynamicRef", "$recursiveRef"} & node.keys():
        raise ValueError("unsupported tool schema reference")
    if "$ref" in node:
        _resolve(root, node)
    types = node.get("type", [])
    is_object = (
        "object" in types
        or "properties" in node
        or (node is root and "$ref" not in node)
    )
    if (
        strict
        and is_object
        and (
            node.get("additionalProperties") is not False
            or set(node.get("required", [])) != set(node.get("properties", {}))
        )
    ):
        raise ValueError(
            "strict objects require every property and additionalProperties=false"
        )
    for key in (
        "properties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "patternProperties",
    ):
        for child in node.get(key, {}).values():
            _guard(root, child, strict)
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        for child in node.get(key, []):
            _guard(root, child, strict)
    for key in (
        "items",
        "not",
        "if",
        "then",
        "else",
        "contains",
        "additionalProperties",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    ):
        if key in node:
            _guard(root, node[key], strict)


@lru_cache(maxsize=64)
def _compile(schema_text, strict):
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    from referencing import Registry

    schema = json.loads(schema_text)
    try:
        Draft202012Validator.check_schema(schema)
        _guard(schema, schema, strict)
        return Draft202012Validator(
            schema,
            registry=Registry(),
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
    except (SchemaError, RecursionError, TypeError, AttributeError, re.error) as exc:
        raise ValueError("invalid tool parameter schema") from exc


def _validator(schema, strict):
    # Bound retained schemas independently of the HTTP body size.
    text = _json(schema)
    compile_schema = _compile if len(text) <= 32768 else _compile.__wrapped__
    return compile_schema(text, strict)


@dataclass
class ToolPolicy:
    specs: dict[str, dict]
    custom: set[str]
    mode: str
    name: str | None
    parallel: bool
    thinking: bool
    prefix: str = ""

    def schema(self, name, key):
        """Argument type hints for the XML parser. Full validation follows."""
        root = self.specs[name]["parameters"]
        params = _resolve(root, root)
        prop = _resolve(
            root,
            params.get("properties", {}).get(
                key, params.get("additionalProperties", {})
            ),
        )
        choices = prop.get("anyOf") or prop.get("oneOf")
        if choices and "type" not in prop:
            types = []
            for child in choices:
                t = _resolve(root, child).get("type", [])
                types.extend(t if isinstance(t, list) else [t])
            if types:
                return dict(prop, type=list(dict.fromkeys(types)))
        return prop

    def check(self, name, arguments):
        if not isinstance(name, str) or name not in self.specs:
            raise ValueError("model selected an unavailable tool")
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")
        _json(arguments)
        spec = self.specs[name]
        validator = _validator(spec["parameters"], bool(spec.get("strict")))
        try:
            valid = validator.is_valid(arguments)
        except Exception as exc:
            raise ValueError("unable to validate generated tool arguments") from exc
        if not valid:
            raise ValueError("tool arguments do not match the schema")


def _definition(item):
    kind, name, data = _spec(item)
    if item.keys() - {"type", kind} or not isinstance(data.get("description", ""), str):
        raise ValueError("invalid tool definition")
    if kind == "custom":
        if data.keys() - {"name", "description", "format"} or data.get(
            "format", {"type": "text"}
        ) != {"type": "text"}:
            raise ValueError("only text custom tools are supported")
        schema = {
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
            "additionalProperties": False,
        }
        _validator(schema, False)
        return {
            "name": name,
            "description": data.get("description", ""),
            "parameters": schema,
        }, True
    if data.keys() - {"name", "description", "parameters", "strict"}:
        raise ValueError("unsupported function definition field")
    strict = data.get("strict")
    if strict is not None and type(strict) is not bool:
        raise ValueError("strict must be boolean")
    schema = data.get(
        "parameters",
        {"type": "object", "properties": {}, "additionalProperties": False},
    )
    if not isinstance(schema, dict) or schema.get("type", "object") != "object":
        raise ValueError("tool parameters require an object schema")
    _validator(schema, bool(strict))
    return dict(data, parameters=schema), False


def _choice(choice, specs, custom):
    if not isinstance(choice, dict):
        if choice not in ("auto", "none", "required") or (
            not specs and choice != "none"
        ):
            raise ValueError("invalid tool_choice or missing tools")
        return choice, None, specs
    mode = "named"
    selected = [choice]
    if choice.get("type") == "allowed_tools":
        allowed = choice.get("allowed_tools")
        if (
            set(choice) != {"type", "allowed_tools"}
            or not isinstance(allowed, dict)
            or set(allowed) != {"mode", "tools"}
        ):
            raise ValueError("invalid allowed_tools")
        mode, selected = allowed["mode"], allowed["tools"]
        if (
            mode not in ("auto", "required")
            or not isinstance(selected, list)
            or not selected
        ):
            raise ValueError("invalid allowed_tools mode or list")
    keep = {}
    for tool in selected:
        kind, name, data = _spec(tool)
        if (
            set(tool) != {"type", kind}
            or set(data) != {"name"}
            or name not in specs
            or name in keep
            or (kind == "custom") != (name in custom)
        ):
            raise ValueError("invalid or unavailable tool_choice")
        keep[name] = specs[name]
    return mode, name if mode == "named" else None, keep


def parse_tools(body):
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body, None
    if any(
        isinstance(m, dict)
        and (m.get("role") == "tool" or "tool_calls" in m or "tool_call_id" in m)
        for m in messages
    ):
        body = dict(body, messages=_history(messages))
    if not ("tools" in body or "tool_choice" in body or "parallel_tool_calls" in body):
        return body, None
    tools = body.get("tools", [])
    parallel = body.get("parallel_tool_calls", True)
    if not isinstance(tools, list) or len(tools) > 128 or type(parallel) is not bool:
        raise ValueError("expected at most 128 tools and a boolean parallel_tool_calls")
    specs, custom = {}, set()
    for item in tools:
        spec, is_custom = _definition(item)
        key = spec["name"]
        if key in specs:
            raise ValueError("duplicate tool name")
        specs[key] = spec
        if is_custom:
            custom.add(key)
    choice = body.get("tool_choice", "auto" if specs else "none")
    mode, name, specs = _choice(choice, specs, custom)
    if mode == "none":
        body = body.copy()
        body.pop("tools", None)
        return body, None
    options = {"enable_thinking": False}
    options.update(body.get("chat_template_kwargs", {}))
    prompt_tools = [{"type": "function", "function": spec} for spec in specs.values()]
    return dict(body, tools=prompt_tools, chat_template_kwargs=options), ToolPolicy(
        specs, custom & specs.keys(), mode, name, parallel, options["enable_thinking"]
    )
