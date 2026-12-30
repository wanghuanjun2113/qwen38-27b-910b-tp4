"""Reasoning boundaries independent of tokenization, burst size and transport."""

import os
import unittest
from pathlib import Path

from qweninfer.api.protocol import validate
from qweninfer.api.reasoning import ReasoningParser, reasoning_mode
from qweninfer.api.tool_calling.parser import ToolParser
from qweninfer.api.tool_calling.request import parse_tools
from qweninfer.models.qwen38.frontend import Frontend

CHAT = "/v1/chat/completions"
MODEL = "qwen3.6"
HISTORY = [{"role": "user", "content": "demo"}]
CALL = "<tool_call>\n<function=echo>\n<parameter=arg>\n<think>literal</think>\n</parameter>\n</function>\n</tool_call>"


class Reasoning(unittest.TestCase):
    def test_flags(self):
        for args, want in [
            ({}, None),
            ({"enable_reasoning_parser": False}, None),
            ({"include_reasoning": True}, True),
            ({"include_reasoning": False}, False),
            ({"enable_reasoning_parser": True}, True),
            ({"enable_reasoning_parser": False, "include_reasoning": True}, None),
            ({"enable_reasoning_parser": False, "include_reasoning": False}, False),
            ({"enable_reasoning_parser": True, "include_reasoning": False}, False),
            ({"enable_reasoning_parser": True, "include_reasoning": True}, True),
        ]:
            self.assertIs(reasoning_mode(args), want)

    def test_validation(self):
        for key in ("enable_reasoning_parser", "include_reasoning"):
            for bad in (None, "true", 1, 0, {}, []):
                with self.assertRaises(ValueError):
                    validate({"messages": HISTORY, key: bad}, CHAT, MODEL)
            with self.assertRaises(ValueError):
                validate({"prompt": "demo", key: True}, "/v1/completions", MODEL)
            validate({"messages": HISTORY, key: True}, "/tokenize", MODEL)
        with self.assertRaises(ValueError):
            validate(
                dict(messages=HISTORY, logprobs=True, include_reasoning=False),
                CHAT,
                MODEL,
            )

    def assert_events(self, chunks, thinking, reason, answer):
        for show in (True, False):
            p = ReasoningParser(None, thinking, show)
            events = []
            for text in chunks:
                events.extend(p.feed(text))
            events.extend(p.feed("", "stop"))
            self.assertEqual("".join(x.get("content", "") for x in events), answer)
            self.assertEqual(
                "".join(x.get("reasoning", "") for x in events), reason if show else ""
            )
            for event in events:
                if "content" not in event:
                    self.assertTrue(show)
                    self.assertEqual(event["reasoning"], event["reasoning_content"])
                else:
                    self.assertEqual(set(event), {"content"})

    def test_cuts(self):
        for raw, thinking, reason, answer in [
            ("α🧪</think>尾部", True, "α🧪", "尾部"),
            ("<think>a</think>y", True, "a", "y"),
            ("<think></think>y", False, "", "y"),
            ("a<think>b</think>c</think>d", True, "abc", "d"),
            ("<think>a<think>b</think>c</think>d", False, "abc", "d"),
            ("<think>open", False, "open", ""),
            (
                "```txt\n<think>literal</think>\n```",
                False,
                "",
                "```txt\n<think>literal</think>\n```",
            ),
            (
                "`</think>`<tool_call></think>answer",
                True,
                "`</think>`<tool_call>",
                "answer",
            ),
            ("A<think>x</think>B<think>y</think>C", False, "xy", "ABC"),
            ("</think>plain", False, "", "plain"),
        ]:
            for i in range(len(raw) + 1):
                with self.subTest(raw=raw, cut=i):
                    self.assert_events([raw[:i], raw[i:]], thinking, reason, answer)
            self.assert_events(list(raw), thinking, reason, answer)

    def test_template_separator_only(self):
        for suffix, expected in [
            ("\n\n  Hello\n\nend", "  Hello\n\nend"),
            ("\n\n\nA", "\nA"),
            ("\n\n", ""),
            ("\nA", "\nA"),
            ("  A", "  A"),
        ]:
            raw = "meta</think>" + suffix
            for i in range(len(raw) + 1):
                self.assert_events([raw[:i], raw[i:]], True, "meta", expected)

    def test_first_visible_events_are_incremental(self):
        p = ReasoningParser(None, True, True)
        self.assertEqual(
            p.feed("a</th"), [{"reasoning": "a", "reasoning_content": "a"}]
        )
        self.assertEqual(p.feed("ink>abc"), [{"content": "abc"}])
        self.assertEqual(p.feed("def", "stop"), [{"content": "def"}])

    def test_hidden_truncation(self):
        text = "private</think>"
        for end in ("length", "stop"):
            for i in range(len(text) + 1):
                p = ReasoningParser(None, True, False)
                self.assertEqual(p.feed(text[:i], end), [])

    def test_nested_fake_tool_and_real_arguments(self):
        _, pol = parse_tools(
            dict(
                messages=HISTORY,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "echo",
                            "parameters": {
                                "type": "object",
                                "properties": {"arg": {"type": "string"}},
                            },
                        },
                    }
                ],
                chat_template_kwargs={"enable_thinking": True},
                parallel_tool_calls=False,
            )
        )
        raw = "a<think>b</think>" + CALL.replace("echo", "fake") + "</think>" + CALL
        for size in [1, 3, 7, 32, len(raw)]:
            p = ToolParser(pol, include=False)
            args = ""
            for i in range(0, len(raw), size):
                items, finish = p.feed(raw[i : i + size], None)
                for e in items:
                    self.assertEqual(set(e), {"tool_calls"})
                    args += e["tool_calls"][0]["function"]["arguments"]
            self.assertEqual(finish, "tool_calls")
            self.assertEqual(len(p.calls), 1)
            self.assertEqual(args, '{"arg":"<think>literal</think>"}')

    def test_literal_tool_tag_after_thought(self):
        # A tool name mentioned in prose is not an executable call.
        raw = "note</think>\n\n<tool_call> is a literal"
        _, policy = parse_tools(
            dict(
                messages=HISTORY,
                tools=[{"type": "function", "function": {"name": "echo"}}],
                chat_template_kwargs={"enable_thinking": True},
            )
        )
        for size in [1, 7, len(raw)]:
            for include in (None, True, False):
                p = ToolParser(policy, include=include)
                chunks = []
                for j in range(0, len(raw), size):
                    parts, end = p.feed(
                        raw[j : j + size], "stop" if j + size >= len(raw) else None
                    )
                    chunks.extend(parts)
                self.assertEqual(end, "stop")
                self.assertEqual(p.calls, [])
                answer = "".join(e.get("content", "") for e in chunks)
                self.assertEqual(
                    answer, raw if include is None else "<tool_call> is a literal"
                )

    def test_history_aliases(self):
        model = Path(os.getenv("MODEL_DIR", "/model"))
        front = Frontend(model)

        def prompt(**kwargs):
            row = dict(role="assistant", content="a", **kwargs)
            ids, _ = front.prompt(dict(messages=HISTORY + [row] + HISTORY))
            self.assertEqual(row, dict(role="assistant", content="a", **kwargs))
            return ids

        ids = prompt(reasoning="abc")
        self.assertEqual(ids, prompt(reasoning_content="abc"))
        self.assertEqual(ids, prompt(reasoning="abc", reasoning_content="abc"))
        self.assertNotEqual(ids, prompt())
        for bad in (
            dict(reasoning="a", reasoning_content="b"),
            dict(reasoning=1),
            dict(reasoning_content=[]),
        ):
            with self.assertRaises(ValueError):
                prompt(**bad)
