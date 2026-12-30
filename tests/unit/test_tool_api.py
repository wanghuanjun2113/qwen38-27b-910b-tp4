"""Wire tests use the real HTTP layer, tokenizer, scheduler and controlled verified spans."""

import asyncio
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from qweninfer.models.qwen38.tokenizer import encode
from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.api.server import Service

CHAT = "/v1/chat/completions"
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
BODY = dict(messages=[dict(role="user", content="查天气")], tools=[LOOKUP])
CALL = "<tool_call>\n<function=lookup>\n<parameter=city>\n北京🌏\n</parameter>\n</function>\n</tool_call>"


class Replay:
    revision = "fixture"

    def run(self, step):
        rows = []
        for r, w in zip(step.rows, step.lengths(), strict=True):
            width = 1 if step.prefill else min(self.burst, w)
            rows.append(self.tokens[len(r.out) : len(r.out) + width])
        return rows, None


class ToolHTTP(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.getenv("MODEL_DIR", "/model")))

    async def asyncSetUp(self):
        self.native = Replay()
        self.service = Service(
            SimpleNamespace(pages=1025, width=32, chunk=4096), self.native, self.front
        )
        self.client = TestClient(TestServer(self.service.app()))
        await self.client.start_server()
        self.task = asyncio.create_task(self.service.drive())

    async def asyncTearDown(self):
        await self.client.close()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def generate(self, raw, stream=False, burst=32, **options):
        self.native.tokens = encode(self.front.tokens, raw) + [248046]
        self.native.burst = burst
        data = dict(BODY, stream=stream, **options)
        if stream:
            data["stream_options"] = {"include_usage": True}
        response = await self.client.post(CHAT, json=data)
        if not stream or response.status != 200:
            return response.status, await response.json()
        parts = [
            p[6:]
            for p in (await response.text()).splitlines()
            if p.startswith("data: ")
        ]
        self.assertEqual(parts[-1], "[DONE]")
        self.assertEqual(parts.count("[DONE]"), 1)
        events = list(map(json.loads, parts[:-1]))
        self.assertEqual(len({e["id"] for e in events}), 1)
        return 200, events

    async def test_sse_wire_equivalence(self):
        raw = CALL + "\n" + CALL.replace("北京🌏", "東京")
        _, payload = await self.generate(raw)
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        for burst in [1, 4, 7, 32]:
            _, events = await self.generate(raw, True, burst)
            self.assertEqual(events[-1]["choices"], [])
            self.assertEqual(events[-1]["usage"], payload["usage"])
            self.assertEqual(events[0]["choices"][0]["delta"], {"role": "assistant"})
            calls = []
            final = []
            for event in events[:-1]:
                c = event["choices"][0]
                if c["finish_reason"]:
                    final.append(c["finish_reason"])
                for d in c["delta"].get("tool_calls", []):
                    if "id" in d:
                        self.assertEqual(d["index"], len(calls))
                        self.assertEqual(d["type"], "function")
                        self.assertEqual(d["function"]["name"], "lookup")
                        calls.append("")
                    calls[d["index"]] += d["function"]["arguments"]
            self.assertEqual(final, ["tool_calls"])
            self.assertEqual(
                calls,
                [c["function"]["arguments"] for c in choice["message"]["tool_calls"]],
            )

    async def test_no_parallel_even_inside_verified_burst(self):
        for width in (1, 7, 32):
            _, payload = await self.generate(
                CALL + "\n" + CALL, burst=width, parallel_tool_calls=False
            )
            self.assertEqual(len(payload["choices"][0]["message"]["tool_calls"]), 1)
            self.assertEqual(
                payload["usage"]["completion_tokens"],
                len(encode(self.front.tokens, CALL)),
            )

    async def test_named_prefix_and_tokenize(self):
        choice = {"type": "function", "function": {"name": "lookup"}}
        prompt = await self.client.post(
            "/tokenize", json=dict(BODY, tool_choice=choice)
        )
        meta = await prompt.json()
        text = self.front.tokens.decode(meta["tokens"], skip_special_tokens=False)
        self.assertTrue(text.endswith("<tool_call>\n<function=lookup>\n"))
        _, payload = await self.generate(
            CALL.split("<function=lookup>\n")[1], tool_choice=choice
        )
        self.assertEqual(payload["usage"]["prompt_tokens"], meta["count"])
        self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")

    async def test_invalid_results_do_not_poison_next_request(self):
        for raw in (
            CALL.replace("lookup", "missing"),
            CALL.replace("city", "wrong"),
            CALL[:-4],
        ):
            status, payload = await self.generate(raw)
            self.assertEqual(status, 502)
            self.assertEqual(payload["error"]["type"], "invalid_tool_call")
            _, events = await self.generate(raw, True)
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], "error")
            self.assertEqual(events[-1]["error"]["type"], "invalid_tool_call")
            self.assertFalse(
                any(e["choices"][0]["finish_reason"] == "tool_calls" for e in events)
            )
        status, payload = await self.generate("no tools needed")
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["message"]["content"], "no tools needed")
        self.assertEqual(self.service.inflight, 0)
        self.assertEqual(len(self.service.queue.free), 1025)

    async def test_autodetect_only_when_enabled(self):
        for extra in (dict(tools=[]), dict(tool_choice="none")):
            _, payload = await self.generate(CALL, **extra)
            msg = payload["choices"][0]["message"]
            self.assertEqual(msg["content"], CALL)
            self.assertNotIn("tool_calls", msg)
        _, payload = await self.generate("answer.END more", stop=[".END"])
        self.assertEqual(payload["choices"][0]["message"]["content"], "answer")

    async def test_max_tokens_never_completes_partial_call(self):
        _, payload = await self.generate(CALL, max_tokens=9)
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("tool_calls", choice["message"])
        _, events = await self.generate(CALL, True, max_tokens=9)
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 9)
