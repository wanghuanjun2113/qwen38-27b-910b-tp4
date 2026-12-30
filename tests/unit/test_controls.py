"""Request controls at the native boundary and on the committed output path."""

import ctypes as ct
import json
import os
import unittest
from pathlib import Path

from qweninfer.api.protocol import ByteTokens, TextStream, chat_options, validate
from qweninfer.api.reasoning import ReasoningParser
from qweninfer.api.structured import Compiler, StructuredStream, response_schema
from qweninfer.engine.controls import (
    END_THINK,
    MASK_SIZE,
    Controls,
    Rule,
    prepare_rules,
)
from qweninfer.engine.runtime import Runtime
from qweninfer.engine.scheduler import (
    SLOTS,
    TOKEN_COUNT,
    WIDTH,
    Queue,
    Request,
    Step,
    policy_snapshot,
)
from qweninfer.models.qwen38.frontend import Frontend

CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
MODEL = "qwen3.6"
CHAT_BODY = {"messages": [{"role": "user", "content": "test"}]}
SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


def mask(rule):
    ptr = ct.c_void_p.from_buffer(rule, Rule.allowed.offset).value
    return ct.string_at(ptr, MASK_SIZE) if ptr else None


def allowed(bits, token):
    return bits is None or bool(bits[token >> 3] & (1 << (token & 7)))


class Params(unittest.TestCase):
    def test_penalty_ranges(self):
        for name in ("presence_penalty", "frequency_penalty"):
            for endpoint, body in ((CHAT, CHAT_BODY), (TEXT, {"prompt": [21]})):
                for value in (
                    True,
                    False,
                    None,
                    [],
                    "0",
                    2.01,
                    -2.01,
                    float("nan"),
                    float("inf"),
                    10**400,
                ):
                    with (
                        self.subTest(name=name, value=value),
                        self.assertRaises(ValueError),
                    ):
                        validate({**body, name: value}, endpoint, MODEL)
                for value in (0, -2, 2, 0.5):
                    self.assertIsNone(
                        validate({**body, name: value}, endpoint, MODEL)[2]
                    )

    def test_budget(self):
        for value in (0, 1, 780, None, -1):
            validate(dict(CHAT_BODY, thinking_token_budget=value), CHAT, MODEL)
        for value in (-2, 1.0, True, "3", [], {}):
            with self.assertRaises(ValueError):
                validate(dict(CHAT_BODY, thinking_token_budget=value), CHAT, MODEL)
        for opt in ({"thinking_token_budget": 1}, {"reasoning_effort": "none"}):
            with self.assertRaises(ValueError):
                validate(dict(prompt="a", **opt), TEXT, MODEL)

    def test_effort(self):
        for raw, target in (
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "xhigh"),
            ("max", "xhigh"),
            ("xhigh", "xhigh"),
            ("none", None),
        ):
            options = dict(preserve_thinking=False)
            body = dict(CHAT_BODY, reasoning_effort=raw, chat_template_kwargs=options)
            opts = chat_options(body)["chat_template_kwargs"]
            self.assertEqual(options, {"preserve_thinking": False})
            self.assertEqual(opts.get("reasoning_effort"), target)
            self.assertIs(opts["enable_thinking"], target is not None)
        for opts in [
            {"reasoning_effort": "random"},
            {"reasoning_effort": []},
            {
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": True},
            },
            {
                "reasoning_effort": "medium",
                "chat_template_kwargs": {"reasoning_effort": "low"},
            },
        ]:
            with self.assertRaises(ValueError):
                validate(dict(CHAT_BODY, **opts), CHAT, MODEL)

    def test_response_format(self):
        spec = {"name": "demo", "schema": SCHEMA, "strict": True}
        self.assertEqual(
            response_schema(
                {"response_format": {"type": "json_schema", "json_schema": spec}}
            ),
            SCHEMA,
        )
        for val in (SCHEMA, json.dumps(SCHEMA)):
            self.assertEqual(
                response_schema({"structured_outputs": {"json": val}}), SCHEMA
            )
        for fmt in (
            "json",
            {},
            {"type": "json_schema"},
            {"type": "invalid"},
            {"type": "json_schema", "json_schema": {**spec, "strict": 1}},
            {"type": "json_schema", "json_schema": {**spec, "name": "a b"}},
            {"type": "json_schema", "json_schema": {"name": "n"}},
        ):
            with self.assertRaises(ValueError):
                response_schema({"response_format": fmt})
        with self.assertRaises(ValueError):
            response_schema(
                {
                    "structured_outputs": {"json": SCHEMA},
                    "response_format": {"type": "text"},
                }
            )


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.environ.get("MODEL_DIR", "/model")))
        cls.compiler = Compiler(cls.front.tokens)
        cls.table = ByteTokens(cls.front.tokens)

    def stream(self, schema, *, thinking=False, include=True):
        stream = StructuredStream(
            self.compiler.prepare(schema),
            TextStream(self.table, True, []),
            True,
            include,
            thinking,
        )
        return stream

    def test_no_prompt_or_rejected_draft_counted(self):
        c = Controls(-1.2, 0.65, None, False, None)
        r = Request([5, 5, 5], 11, control=c)
        q = Queue(1025, 32)
        q.pending.append(r)
        first = q.schedule()
        self.assertTrue(first.controlled)
        self.assertEqual(prepare_rules(first)[0].counts[5], 0)
        list(q.commit(first, [[5]]))
        r.hint = 9
        step = q.schedule()
        self.assertEqual(step.width, 2)
        a, b = prepare_rules(step)
        self.assertEqual((a.counts[5], b.counts[5], b.counts[9], b.prior), (1, 1, 0, 9))
        list(q.commit(step, [[7]]))
        self.assertEqual((c.counts[5], c.counts[7], c.counts[9]), (1, 1, 0))
        other = Request([5], 2)
        rules = prepare_rules(Step((r, other), False, 2, True, controlled=True))
        self.assertFalse(rules[2].counts)
        self.assertIsNone(mask(rules[3]))
        self.assertEqual(ct.sizeof(Rule), 40)

    def test_failed_sampler_only_invalidates_verified_position(self):
        class Fake:
            def execute_controlled(self, inp, pages, out, logits, media, rules):
                out[:4] = [32, 0 if self.accepted else -1, 65, -1]
                out[WIDTH * SLOTS : WIDTH * SLOTS + 2] = [67, 66]
                rules[1].failed = 1
                return 0

        runtime = Runtime.__new__(Runtime)
        runtime.lib = Fake()
        for accept in (False, True):
            rows = [
                Request(
                    [17],
                    10,
                    out=[18],
                    done=1,
                    slot=i,
                    pages=[i],
                    uploaded=1,
                    hint=32 if accept else 57,
                    control=Controls(0.6, 0.3, None, False, None),
                )
                for i in range(2)
            ]
            step = Step(tuple(rows), False, 2, True, controlled=True)
            runtime.lib.accepted = accept
            values, _ = runtime.run(step)
            self.assertEqual(values, [[TOKEN_COUNT if accept else 32], [65]])
            self.assertEqual([r.hint for r in rows], [67, 66])

    def test_masks_and_rollback(self):
        s = self.stream(SCHEMA)
        c = Controls(0, 0, None, False, s)
        r = Request([90], 30, control=c, stopper=s)
        tokens = self.compiler.ll.tokenize_str('{"ok":true}') + [248046]
        for i, t in enumerate(tokens):
            before = s.mask()
            r.hint = t
            rules = prepare_rules(Step((r,), False, 2, True, controlled=True))
            self.assertEqual(before, mask(rules[0]))
            self.assertTrue(allowed(before, t))
            if i + 1 < len(tokens):
                self.assertTrue(allowed(mask(rules[1]), tokens[i + 1]))
            # Preview an impossible branch, then take the actual branch.
            s.mask(999)
            self.assertEqual(s.mask(), before)
            s.trim([t], "stop" if t == 248046 else None)
        self.assertEqual("".join(s.parts), '{"ok":true}')
        self.assertTrue(s.complete and s.valid())
        s.parts = ['{"ok":1}']
        self.assertFalse(s.valid())
        s.parts = ['{"ok":true,"ok":false}']
        self.assertFalse(s.valid())

    def test_schema_literals_and_termination(self):
        value = {
            "message": "<think>a</think> <tool_call> <|im_end|> <|endoftext|> e\u0301🍎",
            "ok": True,
        }
        raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
        for show in (True, False):
            s = self.stream({"const": value}, thinking=True, include=show)
            ids = [32, END_THINK] + self.compiler.ll.tokenize_str(raw) + [248046]
            parts = []
            for i in range(0, len(ids), 3):
                s.trim(ids[i : i + 3], "stop" if i + 3 >= len(ids) else None)
                parts.extend(s.text)
            self.assertEqual("".join(p.get("content", "") for p in parts), raw)
            self.assertEqual(any("reasoning" in p for p in parts), show)
        with self.assertRaises(ValueError):
            self.stream(SCHEMA).trim([248046], "stop")
        with self.assertRaises(ValueError):
            self.stream(SCHEMA).trim([32], None)
        s = self.stream(SCHEMA)
        token = self.compiler.ll.tokenize_str('{"ok":true}')[0]
        self.assertEqual(s.trim([token], "length")[1], "length")

    def test_invalid_schema(self):
        for schema in (
            {"$ref": "https://example.invalid/schema"},
            {"$ref": "#/missing"},
            {"$id": "file:///bad"},
            {"type": "nonsense"},
            {"type": "integer", "minimum": 5, "maximum": 1},
            {"type": "object", "description": "x" * 65536},
        ):
            with (
                self.subTest(schema_type=schema.get("type")),
                self.assertRaises(ValueError),
            ):
                self.compiler.prepare(schema)

    def test_budget_end_held_or_consumed_by_stop(self):
        for stop in ("</think>", "</think>x"):
            p = ReasoningParser(TextStream(self.table, True, [stop]), True, False)
            c = Controls(0, 0, 0, True, None)
            p.force_close = True
            ids, finish = p.trim([END_THINK], None)
            c.commit(ids, p, finish)
            self.assertEqual(c.reason_tokens, 0)
            self.assertFalse(c.needs_rules(1))
            if not finish:
                p.trim([32], "length")
                self.assertEqual(p.text, [{"content": "A"}])

    def test_cross_thought_boundary(self):
        s = self.stream(SCHEMA, thinking=True)
        c = Controls(0, 0, 0, True, s)
        r = Request([90], 30, control=c, stopper=s, hint=END_THINK)
        step = Step((r,), False, 2, True, controlled=True)
        a, b = prepare_rules(step)
        self.assertEqual(sum(i.bit_count() for i in mask(a)), 1)
        self.assertTrue(allowed(mask(a), END_THINK))
        self.assertEqual(mask(b), s.mask())
        self.assertFalse(allowed(mask(b), END_THINK))

    def test_budget_and_total_clipping(self):
        for width in (1, 7, 32):
            for limit, budget in (
                (1, 0),
                (6, 0),
                (6, 1),
                (6, 2),
                (6, 6),
                (10, 5),
                (16, 32),
                (45, 33),
            ):
                q = Queue(1025, width)
                _, q.select = policy_snapshot(q.chunk, width)
                c = Controls(0, 0, budget, True, None)
                p = ReasoningParser(TextStream(self.table, True, []), True, False)
                r = Request([12], limit, control=c, stopper=p)
                q.pending.append(r)
                output = []
                while (step := q.schedule()) is not None:
                    rules = prepare_rules(step) if step.controlled else None
                    chosen = []
                    for i in range(1 if step.prefill else step.width):
                        bits = mask(rules[i]) if rules is not None else None
                        t = 32 if allowed(bits, 32) else END_THINK
                        self.assertTrue(allowed(bits, t))
                        chosen.append(t)
                        if t == END_THINK:
                            break
                    r.hint = 32
                    _, _, finish = next(q.commit(step, [chosen]))
                    output.extend(x["content"] for x in p.text if "content" in x)
                self.assertEqual(finish, "length")
                self.assertEqual(len(r.out), limit)
                self.assertEqual(c.reason_tokens, min(budget, limit))
                self.assertEqual("".join(output), "A" * max(limit - budget - 1, 0))
                self.assertEqual(q.controlled, 0)
                self.assertEqual(len(q.free), 1025)
