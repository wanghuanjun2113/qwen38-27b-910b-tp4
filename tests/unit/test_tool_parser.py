"""Fragmentation and fail-closed checks on verified output (no model required)."""

import json
import random
import unittest

from qweninfer.api.tool_calling.request import parse_tools
from qweninfer.api.tool_calling.parser import ToolParser


def tool(name, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": params,
                "required": list(params),
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def block(name, **args):
    entries = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{entries}</function>\n</tool_call>"


STR = {"type": "string"}
TOOLS = [
    tool("echo", value=STR),
    tool("ping"),
    tool(
        "run",
        count={"type": "integer"},
        flag={"type": "boolean"},
        meta={
            "type": "object",
            "properties": {"key": STR},
            "required": ["key"],
            "additionalProperties": False,
        },
        rows={"type": "array", "items": STR},
        end={"type": ["string", "null"]},
    ),
]
RAW = ' 01\\雪 "🌍" <tag>\n  ᄀ\n'
VAL = {
    "count": 12,
    "flag": False,
    "meta": {"key": "東京"},
    "rows": ["a", "b"],
    "end": None,
}
SAMPLE = (
    block("echo", value=RAW)
    + "\n"
    + block("ping")
    + "\n"
    + block("run", **{k: json.dumps(v) for k, v in VAL.items()})
)


def policy(**kw):
    return parse_tools(
        dict(messages=[dict(role="user", content="test")], tools=TOOLS, **kw)
    )[1]


def collect(parser, pieces, final="stop"):
    calls, content = [], []
    for i, piece in enumerate(pieces):
        parts, reason = parser.feed(piece, final if i == len(pieces) - 1 else None)
        for d in parts:
            if "content" in d:
                content.append(d["content"])
            for call in d.get("tool_calls", []):
                index = call["index"]
                if "id" in call:
                    assert index == len(calls) and call["type"] == "function"
                    calls.append(
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["function"]["name"],
                                "arguments": "",
                            },
                        }
                    )
                calls[index]["function"]["arguments"] += call["function"]["arguments"]
    return "".join(content), calls, reason


class ParserTests(unittest.TestCase):
    def check_parts(self, pieces):
        p = ToolParser(policy())
        text, calls, reason = collect(p, pieces)
        self.assertEqual((text, reason), ("prefix", "tool_calls"))
        self.assertEqual(calls, p.calls)
        self.assertEqual(len({c["id"] for c in calls}), 3)
        self.assertEqual(
            [json.loads(c["function"]["arguments"]) for c in calls],
            [{"value": RAW}, {}, VAL],
        )

    def test_all_cuts(self):
        data = "prefix" + SAMPLE
        for cut in range(len(data) + 1):
            self.check_parts([data[:cut], data[cut:]])
        for n in (1, 2, 3, 4, 7, 16, 32):
            self.check_parts([data[i : i + n] for i in range(0, len(data), n)])
        rng = random.Random(5352)
        for _ in range(100):
            pieces = []
            i = 0
            while i < len(data):
                n = rng.randint(1, 32)
                pieces.append(data[i : i + n])
                i += n
            self.check_parts(pieces)

    def test_progress_during_generation(self):
        p = ToolParser(policy())
        parts, end = p.feed("<tool_call>\n<function=run>\n", None)
        self.assertIsNone(end)
        self.assertEqual(parts[0]["tool_calls"][0]["function"]["name"], "run")
        parts, end = p.feed("<parameter=count>\n9\n</parameter>\n<parameter=flag>", None)
        self.assertIsNone(end)
        self.assertIn('"count":9', parts[0]["tool_calls"][0]["function"]["arguments"])
        self.assertFalse(p.calls)

    def test_forced_continuations(self):
        for prefix in ("<tool_call>\n", "<tool_call>\n<function=echo>\n"):
            data = block("echo", value="001")
            for text in [data, data.removeprefix(prefix)]:
                for n in range(1, 12):
                    p = policy(
                        tool_choice={"type": "function", "function": {"name": "echo"}}
                    )
                    p.prefix = prefix
                    _, calls, reason = collect(
                        ToolParser(p), [text[i : i + n] for i in range(0, len(text), n)]
                    )
                    self.assertEqual(reason, "tool_calls")
                    self.assertEqual(
                        calls[0]["function"]["arguments"], '{"value":"001"}'
                    )

    def test_json_and_thinking(self):
        data = "<think>not a call: " + block("ping") + "</think>ok"
        raw = data + '<tool_call>{"name":"echo","arguments":{"value":"a"}}</tool_call>'
        text, calls, reason = collect(ToolParser(policy()), list(raw))
        self.assertEqual(text, data)
        self.assertEqual(reason, "tool_calls")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "echo")

    def test_bad_outputs(self):
        for data in [
            block("missing"),
            block("echo"),
            block("ping", x="oops"),
            block("echo", value="hi").replace(
                "</function>", "<parameter=value>x</parameter></function>"
            ),
            '<tool_call>{"name":"ping","arguments":{"x":1,"x":1}}</tool_call>',
            "<tool_call><function=echo>",
            "<tool_call>oops",
            block("ping") + "bad suffix",
            SAMPLE.replace("\n12\n", "\n1.2\n"),
            SAMPLE.replace("\nfalse\n", "\nNaN\n"),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                collect(ToolParser(policy()), list(data))
        with self.assertRaises(ValueError):
            collect(ToolParser(policy(tool_choice="required")), ["No."])

    def test_cutoff(self):
        data = block("echo", value="一二")
        for x in range(1, len(data)):
            _, _, reason = collect(ToolParser(policy()), [data[:x]], "length")
            self.assertEqual(reason, "length")
        self.assertEqual(
            collect(ToolParser(policy()), [data], "length")[-1], "tool_calls"
        )
