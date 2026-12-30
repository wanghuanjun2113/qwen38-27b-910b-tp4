"""Request validation and history round-trips using the pinned Qwen template."""

import copy
import os
import unittest
from pathlib import Path

from engine.frontend import Frontend
from engine.tool_request import json_load, parse_tools

QUERY = {"role": "user", "content": "weather in two cities"}
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
FREE = {"type": "custom", "custom": {"name": "write", "format": {"type": "text"}}}
NAMED = {"type": "function", "function": {"name": "lookup"}}


def request(**kwargs):
    return parse_tools({"messages": [QUERY], "tools": [LOOKUP, FREE], **kwargs})


def allowed(*items, mode="auto"):
    return {
        "type": "allowed_tools",
        "allowed_tools": {"mode": mode, "tools": list(items)},
    }


def history():
    calls = [
        {
            "id": "x",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"city":"北京"}'},
        },
        {
            "id": "y",
            "type": "function",
            "function": {"name": "lookup", "arguments": {"city": "大连"}},
        },
    ]
    return [
        QUERY,
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "y", "content": "second answer"},
        {"role": "tool", "tool_call_id": "x", "content": "first answer"},
    ]


class ToolRequest(unittest.TestCase):
    def test_disabled(self):
        body = {"messages": [QUERY]}
        self.assertIs(parse_tools(body)[0], body)
        self.assertEqual(parse_tools(body)[1], None)
        for opts in [{"tool_choice": "none"}, {"tools": []}]:
            prompt, policy = request(**opts)
            self.assertNotIn("tools", prompt)
            self.assertIsNone(policy)
            self.assertNotIn("chat_template_kwargs", prompt)

    def test_defaults_and_named(self):
        body, p = request()
        self.assertEqual(
            (p.mode, p.name, p.thinking, p.parallel), ("auto", None, False, True)
        )
        self.assertEqual(p.custom, {"write"})
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(body["tools"][1]["type"], "function")
        p.check("write", {"input": "value"})
        body, p = request(
            tool_choice=NAMED,
            parallel_tool_calls=False,
            chat_template_kwargs={"enable_thinking": True},
        )
        self.assertEqual(
            (p.mode, p.name, p.thinking, p.parallel), ("named", "lookup", True, False)
        )
        self.assertEqual(list(p.specs), ["lookup"])
        self.assertEqual(body["tools"], [LOOKUP])
        self.assertFalse(p.custom)
        with self.assertRaises(ValueError):
            p.check("write", {"input": "value"})

    def test_required_and_allowed(self):
        self.assertEqual(request(tool_choice="required")[1].mode, "required")
        custom = {"type": "custom", "custom": {"name": "write"}}
        for mode in ("auto", "required"):
            body, p = request(tool_choice=allowed(custom, mode=mode))
            self.assertEqual((p.mode, p.name), (mode, None))
            self.assertEqual(list(p.specs), ["write"])
            self.assertEqual(len(body["tools"]), 1)
        self.assertEqual(request(tool_choice=custom)[1].name, "write")

    def test_choices_rejected(self):
        choices = [
            True,
            "lookup",
            "",
            {},
            {"type": "function", "function": {"name": "write"}},
            {"type": "custom", "custom": {"name": "lookup"}},
            allowed(),
            allowed(NAMED, NAMED),
            allowed(NAMED, mode="none"),
            allowed({"type": "function", "function": {"name": "missing"}}),
        ]
        for choice in choices:
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                request(tool_choice=choice)
        for setting in ["auto", "required", NAMED]:
            with self.assertRaises(ValueError):
                request(tools=[], tool_choice=setting)
        with self.assertRaises(ValueError):
            request(parallel_tool_calls=1)

    def test_bad_tools(self):
        for tools in (
            [LOOKUP, LOOKUP],
            [None],
            [{}],
            [
                {
                    "type": "custom",
                    "custom": {"name": "a", "format": {"type": "grammar"}},
                }
            ],
            [{"type": "function", "function": {"name": "-" * 65}}],
            [{"type": "function", "function": {"name": "a b"}}],
            [
                {
                    "type": "function",
                    "function": {"name": "x", "parameters": {"type": "array"}},
                }
            ],
            [{"type": "function", "function": {"name": "x", "strict": 1}}],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "x",
                        "parameters": {"properties": {"foo": {"type": "foo"}}},
                    },
                }
            ],
            [{"type": "function", "function": {"name": f"x{i}"}} for i in range(129)],
        ):
            with self.subTest(tools=tools[:2]), self.assertRaises(ValueError):
                request(tools=tools)

    def test_arguments(self):
        _, p = request()
        p.check("lookup", {"city": "长沙", "extra": 123})
        for args in (
            {},
            {"city": 17},
            {"city": None},
            {"city": "hello", "v": float("nan")},
            [],
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                p.check("lookup", args)
        for raw in (
            "[NaN]",
            "1e999",
            '{"a":1,"a":2}',
            '{"a":{"b":1,"b":2}}',
            "{}[]",
            '"\\ud800"',
        ):
            with self.assertRaises(ValueError):
                json_load(raw)

    def test_strict_nested_schema(self):
        geo = {
            "type": "object",
            "properties": {"lat": {"type": "number", "minimum": -90, "maximum": 90}},
            "required": ["lat"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {
                "a": {"$ref": "#/$defs/geo"},
                "b": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
            "$defs": {"geo": geo},
        }
        spec = {
            "type": "function",
            "function": {"name": "geo", "strict": True, "parameters": schema},
        }
        _, p = request(tools=[spec])
        self.assertEqual(p.schema("geo", "a")["type"], "object")
        self.assertEqual(p.schema("geo", "b")["type"], ["null", "integer"])
        p.check("geo", {"a": {"lat": 48.72}, "b": None})
        for args in (
            {"a": {"lat": 2}},
            {"a": {"lat": -100}, "b": 2},
            {"a": {"lat": 1, "extra": 1}, "b": 1},
            {"a": {"lat": 1}, "b": True},
        ):
            with self.assertRaises(ValueError):
                p.check("geo", args)
        geo["additionalProperties"] = True
        with self.assertRaises(ValueError):
            request(tools=[spec])
        geo["additionalProperties"] = False
        schema["required"] = ["a"]
        with self.assertRaises(ValueError):
            request(tools=[spec])

    def test_refs(self):
        for ref in (
            "https://invalid.test/example",
            "file:///tmp/not-allowed",
            "#/$defs/missing",
            "#/properties/value",
        ):
            schema = {"type": "object", "properties": {"value": {"$ref": ref}}}
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                request(
                    tools=[
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": schema},
                        }
                    ]
                )

    def test_history(self):
        source = history()
        original = copy.deepcopy(source)
        prompt, _ = request(messages=source)
        self.assertEqual(source, original)
        messages = prompt["messages"]
        self.assertEqual([m["tool_call_id"] for m in messages[2:]], ["x", "y"])
        self.assertEqual(
            messages[1]["tool_calls"][0]["function"]["arguments"], {"city": "北京"}
        )
        source.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "z",
                            "type": "custom",
                            "custom": {"name": "write", "input": "hello"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "z", "content": "saved"},
            ]
        )
        prompt, p = parse_tools({"messages": source})
        self.assertIsNone(p)
        self.assertEqual(
            prompt["messages"][-2]["tool_calls"][0]["function"]["arguments"],
            {"input": "hello"},
        )

    def test_unmatched_calls(self):
        src = history()
        for messages in (
            src[:2],
            src[:3],
            src + [src[-1]],
            src[:2] + [QUERY] + src[2:],
            [QUERY, src[-1]],
            src[:3] + [src[2]],
            src + [dict(QUERY, tool_call_id="x")],
        ):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                request(messages=messages)
        for value in ("not JSON", "[]", "null", '{"k":2,"k":4}', None):
            src = history()
            src[1]["tool_calls"][0]["function"]["arguments"] = value
            with self.assertRaises(ValueError):
                request(messages=src)

    def test_template(self):
        root = Path(os.getenv("MODEL_DIR", "/model"))
        if not root.exists():
            root = Path(__file__).resolve().parents[3] / "reference/sdk"
        front = Frontend(root)
        body, _ = request(messages=history(), tool_choice=NAMED)
        ids, _ = front.prompt(body)
        actual = front.tokens.decode(ids, skip_special_tokens=False)
        self.assertNotIn('"name": "write"', actual)
        self.assertEqual(actual.count("<function=lookup>"), 2)
        self.assertIn("<parameter=city>\n北京\n</parameter>", actual)
        self.assertLess(actual.index("first answer"), actual.index("second answer"))
        self.assertTrue(actual.endswith("<think>\n\n</think>\n\n"))
