"""Service, native ABI and queue regression probes with no NPU dependency."""

import asyncio
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from qweninfer.api import unsupported
from qweninfer.api.protocol import ByteTokens, TextStream
from qweninfer.api.server import Service
from qweninfer.engine.runtime import Runtime
from qweninfer.engine.scheduler import SLOTS, TOKEN_COUNT, WIDTH, Queue, Request, Step
from qweninfer.models.qwen38.frontend import Frontend


def options(**kwargs):
    return SimpleNamespace(
        pages=1025, width=7, chunk=1024, prefix_checkpoints=16, **kwargs
    )


class Device:
    revision = "test"

    def __init__(self, seq=(32, 33, 34)):
        self.seq = list(seq)
        self.blocked = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.crash = False

    def run(self, step):
        self.blocked.set()
        self.gate.wait(5)
        if self.crash:
            raise RuntimeError("device failure")
        result = []
        for r, n in zip(step.rows, step.lengths()):
            pos = len(r.out)
            result.append(self.seq[pos : pos + (1 if step.prefill else n)])
        return result, None


class Guard(unittest.TestCase):
    def test_width_and_raw_abi(self):
        class Lib:
            def execute(self, inp, pages, out, logits, media):
                if self.row is not None:
                    out[: len(self.row)] = self.row
                out[WIDTH * SLOTS] = self.hint
                return self.rc

        dev = Runtime.__new__(Runtime)
        lib = dev.lib = Lib()
        lib.rc = 0
        lib.hint = 32
        r = Request([17], 9, slot=0, done=1, out=[32], pages=[0], uploaded=1)
        s = Step((r,), False, 7, True)
        for row in (
            None,
            [-1] * 7,
            [1, -2, 3, -1, -1, -1, -1],
            [1, -1, 2, -1, -1, -1, -1],
            [1, 2],
            [-5] * 7,
        ):
            lib.row = row
            with self.assertRaises(RuntimeError):
                dev.run(s)
        lib.row = [0, 1] + [-1] * 5
        self.assertEqual(dev.run(s)[0], [[0, 1]])
        lib.hint = TOKEN_COUNT
        with self.assertRaises(RuntimeError):
            dev.run(s)
        lib.hint = 1
        lib.rc = -1
        with self.assertRaises(RuntimeError):
            dev.run(s)

    def test_prefill_transaction(self):
        for ending in ("cancel", "invalid", "success"):
            q = Queue(1025, 7, chunk=256, prefix_slots=4)
            r = Request([32] * 513, 1)
            q.pending.append(r)
            for _ in range(2):
                part = q.schedule()
                list(q.commit(part, [[]]))
                self.assertIsNone(q.prefix.match(Request(r.prompt, 1)))
            if ending == "cancel":
                r.cancelled = True
                self.assertIsNone(q.schedule())
            else:
                last = q.schedule()
                result = list(
                    q.commit(last, [[TOKEN_COUNT if ending == "invalid" else 32]])
                )
                self.assertEqual(
                    result[0][2], "error" if ending == "invalid" else "length"
                )
            self.assertEqual(
                bool(q.prefix.match(Request(r.prompt, 1))), ending == "success"
            )
            q.prefix.clear()
            self.assertEqual(len(q.free), q.pages)

    def test_bad_batch_before_commit(self):
        q = Queue(1025, 7)
        rows = tuple(Request([17], 10, out=[17], done=1) for _ in range(2))
        for batch in ([[32]], [[32], []], [[32], [17] * 8]):
            with self.assertRaises(RuntimeError):
                list(q.commit(Step(rows, False, 7, True), batch))
            self.assertEqual(rows[0].out, [17])


class CommercialAPI(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.environ.get("MODEL_DIR", "/model")))

    async def start(self, **kwargs):
        self.dev = Device()
        self.s = Service(options(**kwargs), self.dev, self.front)
        self.client = TestClient(TestServer(self.s.app(), handler_cancellation=True))
        await self.client.start_server()
        self.drive = asyncio.create_task(self.s.drive())
        self.addAsyncCleanup(self.close)

    async def close(self):
        self.dev.gate.set()
        self.drive.cancel()
        await asyncio.gather(self.drive, return_exceptions=True)
        await self.client.close()

    async def post(self, extra=None, auth=None):
        return await self.client.post(
            "/v1/completions",
            json={"prompt": [32] * 257, "max_tokens": 1, **(extra or {})},
            headers={"Authorization": "Bearer " + auth} if auth else {},
        )

    async def test_api_prefix_endpoints(self):
        base = "/rest/netrsn/v1/netrsn-qwenlarge"
        await self.start(api_prefix=base + "/", single_tenant=True)
        for route, key in (("/health", "ready"), ("/live", "alive"), ("/models", "data")):
            res = await self.client.get(base + route + "?probe=1")
            self.assertEqual(res.status, 200)
            self.assertTrue((await res.json())[key])
        self.assertIn("engine:inflight", await (await self.client.get(base + "/metrics")).text())
        chat = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
        text = {"prompt": [17], "max_tokens": 2}
        for suffix, body, other in (("/chat/completions", chat, text), ("/completions", text, chat)):
            res = await self.client.post(base + "/tokenize", json=body)
            ids = await res.json()
            self.assertEqual(len(ids["tokens"]), ids["count"])
            url = base + suffix
            res = await self.client.post(url, json=body)
            self.assertEqual((await res.json())["usage"]["prompt_tokens"], ids["count"])
            res = await self.client.post(url, json=dict(body, stream=True))
            self.assertTrue((await res.text()).strip().endswith("data: [DONE]"))
            self.assertEqual((await self.client.post(url, json=other)).status, 400)
        res = await self.client.post(base + "/reset_prefix_cache", json={})
        self.assertTrue((await res.json())["ok"])
        for route in ("/health", "/live", "/metrics", "/v1/models", base + "/v1/models"):
            self.assertEqual((await self.client.get(route)).status, 404)
        for route in (
            "/tokenize", "/reset_prefix_cache", "/v1/chat/completions",
            "/v1/completions", base + "/v1/chat/completions",
        ):
            self.assertEqual((await self.client.post(route, json=chat)).status, 404)
        self.assertEqual((await self.client.get(base + "/chat/completions")).status, 405)

    async def test_api_prefix_tenants(self):
        with tempfile.TemporaryDirectory() as tmp:
            keys = Path(tmp) / "keys"
            keys.write_text('{"k":"tenant"}')
            await self.start(api_prefix="/team.x/a_b-1", tenant_keys=keys)
            base = "/team.x/a_b-1"
            self.assertEqual((await self.client.post(base + "/reset_prefix_cache")).status, 403)
            for route in ("/tokenize", "/completions", "/chat/completions"):
                self.assertEqual((await self.client.post(base + route, json={})).status, 401)
            path = Path(tmp) / "unsupported.log"
            with patch.object(unsupported, "LOG_FILE", path):
                res = await self.client.post(
                    base + "/tokenize?private=yes",
                    json={"prompt": [17], "new_option": "private"},
                    headers={"Authorization": "Bearer k"},
                )
                self.assertEqual(res.status, 200)
            log = json.loads(path.read_text())
            self.assertEqual(log["path"], base + "/tokenize")
            self.assertEqual(log["fields"], ["new_option"])
            self.assertNotIn("private", path.read_text())

    async def test_anonymous_has_no_shared_state(self):
        await self.start()
        for _ in range(2):
            r = await self.post({"user": "same", "cache_salt": "public"})
            self.assertEqual(
                (await r.json())["usage"]["prompt_tokens_details"]["cached_tokens"], 0
            )
        self.assertFalse(self.s.queue.prefix.entries)

    async def test_verified_namespaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "keys.json"
            p.write_text(json.dumps({"key-a": "a", "key-b": "b"}))
            await self.start(tenant_keys=p)
        for key in (None, "invalid"):
            self.assertEqual((await self.post(auth=key)).status, 401)
        for key, user, salt, hit in [
            ("a", "x", "s", 0),
            ("b", "x", "s", 0),
            ("a", "x", "s", 256),
            ("a", "y", "s", 0),
            ("a", "x", "t", 0),
            ("b", "x", "s", 256),
        ]:
            reply = await self.post({"user": user, "cache_salt": salt}, "key-" + key)
            self.assertEqual(
                (await reply.json())["usage"]["prompt_tokens_details"]["cached_tokens"],
                hit,
            )
        self.assertEqual((await self.client.post("/reset_prefix_cache")).status, 403)

    async def test_invalid_never_admitted(self):
        await self.start(single_tenant=True)
        for x in [
            {"n": True},
            {"skip_special_tokens": "false"},
            {"stream": "false"},
            {"ignore_eos": "false"},
            {"stream_options": "yes"},
            {"stop": ""},
            {"logprobs": True, "top_logprobs": 1.5},
            {"top_logprobs": 0},
            {"messages": []},
            {"frequency_penalty": 2.01},
            {"response_format": {"type": "json_array"}},
        ]:
            self.assertEqual((await self.post(x)).status, 400, x)
        for bad in ([-1], [248077], [], [[1], [2]], ["a", "b"]):
            self.assertEqual(
                (await self.client.post("/tokenize", json={"prompt": bad})).status, 400
            )
        self.assertEqual(self.s.steps, 0)
        self.assertFalse(self.s.queue.prefix.entries)
        self.assertFalse(self.s.queue.pending)

    async def test_unsupported_fields_are_logged_without_values(self):
        await self.start()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "errors" / "requests.log"
            with patch.object(unsupported, "LOG_FILE", path):
                ref = await (await self.post()).json()
                self.assertFalse(path.exists())
                response = await self.post(
                    {
                        "logit_bias": {"17": -100},
                        "stop_token_ids": [1],
                        "private_extension": "secret-value",
                    }
                )
                self.assertEqual(response.status, 200)
                actual = await response.json()
                self.assertEqual(actual["choices"], ref["choices"])
                self.assertEqual(actual["usage"], ref["usage"])
                body = {
                    "messages": [{"role": "user", "content": "private request body"}],
                    "enable_thinking": False,
                }
                first = await self.client.post("/tokenize", json=body)
                body.update(
                    stream_options={"unknown_flag": True},
                    chat_template_kwargs={"vendor": "secret-value"},
                )
                second = await self.client.post("/tokenize", json=body)
                self.assertEqual(await first.json(), await second.json())
                self.assertEqual(
                    (
                        await self.post({"n": 2, "unsupported_option": "secret-value"})
                    ).status,
                    400,
                )
                records = [json.loads(s) for s in path.read_text().splitlines()]
                self.assertEqual(len(records), 3)
                self.assertEqual(
                    set(records[0]["fields"]),
                    {"logit_bias", "stop_token_ids", "private_extension"},
                )
                self.assertEqual(
                    set(records[1]["fields"]),
                    {"stream_options.unknown_flag", "chat_template_kwargs.vendor"},
                )
                self.assertEqual(records[2]["fields"], ["unsupported_option"])
                self.assertNotIn("secret-value", path.read_text())
                self.assertNotIn("private request body", path.read_text())

    async def test_failed_log_does_not_interrupt_requests(self):
        await self.start()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unwritable" / "requests.log"
            path.parent.write_text("obstruction")
            with patch.object(unsupported, "LOG_FILE", path):
                with self.assertLogs(unsupported.__name__, level="ERROR"):
                    self.assertEqual((await self.post({"typo": 1})).status, 200)
                    self.assertEqual(
                        (await self.post({"typo": 2, "n": True})).status, 400
                    )
                path.parent.unlink()
                self.assertEqual((await self.post({"recovered": 1})).status, 200)
                self.assertEqual(json.loads(path.read_text())["fields"], ["recovered"])
                self.assertEqual((await self.client.get("/health")).status, 200)

    async def test_overlapping_stops_and_accounting(self):
        await self.start()
        self.dev.seq = list(range(32, 39))
        for limit in (5, 7):
            for stream in (False, True):
                r = await self.post(
                    {
                        "stop": ["ABCDEF", "DE"],
                        "max_tokens": limit,
                        "stream": stream,
                        "stream_options": {"include_usage": True},
                    }
                )
                if stream:
                    data = [
                        z[6:]
                        for z in (await r.text()).splitlines()
                        if z.startswith("data: ")
                    ]
                    self.assertEqual(data.pop(), "[DONE]")
                    frames = list(map(json.loads, data))
                    self.assertEqual(
                        "".join(
                            row["text"] for part in frames for row in part["choices"]
                        ),
                        "ABC",
                    )
                    usage = frames[-1]["usage"]
                else:
                    body = await r.json()
                    self.assertEqual(body["choices"][0]["text"], "ABC")
                    usage = body["usage"]
                self.assertEqual(usage["completion_tokens"], 5)
        self.assertEqual(self.s.queue.counters["generation_tokens"], 20)

    def test_unicode_tail(self):
        t = self.front.tokens
        table = ByteTokens(t)
        for text in ("A�", "🧪𠮷A", "👍🏽é", "中文"):
            seq = t.encode(text, add_special_tokens=False).ids
            for n in range(1, len(seq) + 1):
                stream = TextStream(table, True, [])
                got = "".join(
                    stream.decode([v], i == n - 1) for i, v in enumerate(seq[:n])
                )
                self.assertEqual(got, t.decode(seq[:n]))

    async def hold(self):
        self.dev.gate.clear()
        job = asyncio.create_task(self.post())
        self.assertTrue(await asyncio.to_thread(self.dev.blocked.wait, 1))
        return job

    async def test_backpressure_and_timeout(self):
        await self.start(max_inflight=2, queue_timeout=0.25)
        job = await self.hold()
        pending = asyncio.create_task(self.post())
        for _ in range(80):
            if self.s.queue.pending:
                break
            await asyncio.sleep(0.002)
        self.assertEqual((await self.post()).status, 429)
        self.assertEqual((await pending).status, 504)
        self.assertFalse(self.s.queue.pending)
        self.dev.gate.set()
        self.assertEqual((await job).status, 200)

    async def test_no_progress_then_recover(self):
        await self.start(health_timeout=0.05)
        job = await self.hold()
        await asyncio.sleep(0.08)
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.assertEqual((await self.client.get("/live")).status, 200)
        self.assertEqual((await self.post()).status, 503)
        self.dev.gate.set()
        self.assertEqual((await job).status, 200)
        self.assertEqual((await self.client.get("/health")).status, 200)

    async def test_cancel_waiter_before_engine_progress(self):
        await self.start()
        job = await self.hold()
        waiting = await self.post({"stream": True})
        self.assertEqual(len(self.s.queue.pending), 1)
        waiting.close()
        for _ in range(50):
            if not self.s.queue.pending:
                break
            await asyncio.sleep(0.01)
        self.assertFalse(self.s.queue.pending)
        self.dev.gate.set()
        self.assertEqual((await job).status, 200)
        self.assertEqual(self.s.steps, 1)

    async def test_terminal_failure_active_and_queued(self):
        await self.start()
        job = await self.hold()
        waiting = await self.post({"stream": True})
        self.dev.crash = True
        self.dev.gate.set()
        self.assertEqual((await job).status, 500)
        events = await waiting.text()
        self.assertIn('"finish_reason":"error"', events)
        self.assertEqual(events.count("[DONE]"), 1)
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.assertEqual((await self.post()).status, 503)

    async def test_queue_timeout_stream(self):
        await self.start(queue_timeout=0.08)
        job = await self.hold()
        res = await self.post({"stream": True})
        events = await asyncio.wait_for(res.text(), 1)
        self.assertIn('"type":"queue_timeout"', events)
        self.assertEqual(events.count("[DONE]"), 1)
        self.assertEqual(self.s.expired, 1)
        self.assertFalse(self.s.queue.pending)
        self.dev.gate.set()
        await job

    async def test_release_after_fatal(self):
        await self.start(single_tenant=True)
        self.dev.crash = True
        reply = await self.post()
        self.assertEqual(reply.status, 500)
        self.assertEqual(len(self.s.queue.free), 1025)
        self.assertFalse(self.s.queue.active)
        self.assertFalse(self.s.queue.prefix.entries)

    def test_full_vocabulary_bytes(self):
        t = self.front.tokens
        table = ByteTokens(t)
        for skip in [True, False]:
            for start in range(0, TOKEN_COUNT, 503):
                ids = list(range(start, min(start + 503, TOKEN_COUNT)))
                decoder = TextStream(table, skip, [])
                text = "".join(
                    decoder.decode(ids[i : i + 7], i + 7 >= len(ids))
                    for i in range(0, len(ids), 7)
                )
                self.assertEqual(text, t.decode(ids, skip_special_tokens=skip))
