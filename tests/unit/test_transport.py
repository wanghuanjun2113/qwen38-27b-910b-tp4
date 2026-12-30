"""Fault injection at the transport/queue boundary, without device hardware."""

import asyncio
import io
import os
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from qweninfer.api.server import Service
from qweninfer.models.qwen38.frontend import Frontend

PATH = "/v1/completions"
BODY = {"prompt": [32] * 257, "max_tokens": 32, "stream": True}


class Engine:
    revision = "transport-test"

    def run(self, step):
        time.sleep(0.002)
        return [[33] for _ in step.rows], None


class Transport(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.front = Frontend(Path(os.environ.get("MODEL_DIR", "/model")))

    async def start(self, *, size=2, write_timeout=2, cancel=True, queue_timeout=5):
        args = SimpleNamespace(
            pages=1025,
            width=7,
            chunk=128,
            prefix_checkpoints=8,
            max_pending_chunks=size,
            write_timeout=write_timeout,
            single_tenant=True,
            queue_timeout=queue_timeout,
        )
        self.service = Service(args, Engine(), self.front)
        self.client = TestClient(
            TestServer(self.service.app(), handler_cancellation=cancel)
        )
        await self.client.start_server()
        self.driver = asyncio.create_task(self.service.drive())
        self.addAsyncCleanup(self.close)

    async def close(self):
        await self.client.close()
        self.driver.cancel()
        await asyncio.gather(self.driver, return_exceptions=True)

    async def wait(self, check):
        for _ in range(200):
            if check():
                return
            await asyncio.sleep(0.01)
        self.fail("condition timeout")

    async def idle(self):
        s = self.service
        await self.wait(lambda: not s.inflight and not s.queue.active)
        self.assertFalse(s.queue.pending or s.held or s.queue.prefix.live)
        self.assertEqual(len(s.queue.slots), 32)
        self.assertEqual(s.queue.controlled, 0)
        self.assertEqual((await self.client.post("/reset_prefix_cache")).status, 200)
        self.assertEqual(len(s.queue.free), 1025)
        self.assertEqual((await self.client.get("/health")).status, 200)

    async def healthy(self):
        r = await self.client.post(PATH, json=dict(BODY, stream=False, max_tokens=1))
        self.assertEqual(r.status, 200)
        self.assertEqual((await r.json())["choices"][0]["text"], "B")

    def blocked_write(self, event, resume):
        original = web.StreamResponse.write

        async def blocked(response, data):
            if (
                response._req
                and response._req.headers.get("X-Pause")
                and not event.is_set()
            ):
                event.set()
                await resume.wait()
            return await original(response, data)

        return patch.object(web.StreamResponse, "write", blocked)

    async def test_overflow_isolated_and_explicit(self):
        await self.start()
        event, resume = asyncio.Event(), asyncio.Event()
        with self.blocked_write(event, resume):
            r = await self.client.post(
                PATH, json=dict(BODY, frequency_penalty=0.2), headers={"X-Pause": "1"}
            )
            await asyncio.wait_for(event.wait(), 1)
            await self.wait(lambda: self.service.slow == 1)
            self.assertFalse(self.service.queue.active)
            self.assertFalse(self.service.queue.prefix.live)
            await self.healthy()
            resume.set()
            text = await r.text()
            self.assertIn('"type":"slow_client"', text)
            self.assertEqual(text.count('"finish_reason":"error"'), 1)
            self.assertEqual(text.count("[DONE]"), 1)
            self.assertNotIn('"finish_reason":"length"', text)
        await self.idle()

    async def test_blocked_writer_timeout(self):
        await self.start(size=128, write_timeout=0.08)
        event, resume = asyncio.Event(), asyncio.Event()
        with self.blocked_write(event, resume):
            r = await self.client.post(
                PATH, json=dict(BODY, max_tokens=4000), headers={"X-Pause": "1"}
            )
            await asyncio.wait_for(event.wait(), 1)
            await self.healthy()
            with self.assertRaises((aiohttp.ClientError, ConnectionError)):
                await asyncio.wait_for(r.text(), 1)
        await self.idle()
        self.assertEqual(self.service.io_timeouts, 1)

    async def test_disconnect_without_handler_cancellation(self):
        await self.start(size=64, cancel=False)
        job = asyncio.create_task(
            self.client.post(PATH, json=dict(BODY, stream=False, max_tokens=4000))
        )
        await self.wait(lambda: self.service.queue.active)
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
        await self.idle()
        self.assertEqual(self.service.disconnects, 1)
        self.assertLess(self.service.queue.counters["generation_tokens"], 4000)

    async def test_disconnect_in_preprocessing(self):
        await self.start()
        gate, enter = threading.Event(), threading.Event()
        prepare = self.service.prepare

        def blocked(body):
            enter.set()
            gate.wait(2)
            return prepare(body)

        with patch.object(self.service, "prepare", blocked):
            job = asyncio.create_task(self.client.post(PATH, json=BODY))
            await self.wait(enter.is_set)
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            await self.wait(lambda: not self.service.inflight)
            self.assertEqual(self.service.preparing._value, 7)
            gate.set()
            await self.wait(lambda: self.service.preparing._value == 8)
        self.assertEqual(self.service.steps, 0)
        await self.healthy()
        await self.idle()

    async def test_schema_failure_has_no_successful_termination(self):
        await self.start(size=16)
        ids = self.front.tokens.encode("true", add_special_tokens=False).ids + [248046]

        def native(step):
            return [[ids[len(row.out)]] for row in step.rows], None

        self.service.native.run = native
        body = dict(BODY, prompt=[32], structured_outputs={"json": {"const": True}})
        with patch(
            "qweninfer.api.structured.StructuredStream.valid", return_value=False
        ):
            for stream in (False, True):
                r = await self.client.post(PATH, json=dict(body, stream=stream))
                if stream:
                    value = await r.text()
                    self.assertEqual(value.count("[DONE]"), 1)
                    self.assertEqual(value.count('"finish_reason":"error"'), 1)
                    self.assertNotIn('"finish_reason":"stop"', value)
                else:
                    self.assertEqual(r.status, 500)
                    self.assertEqual((await r.json())["error"]["type"], "model_error")
        self.assertEqual(self.service.queue.counters["output_errors"], 2)
        r = await self.client.post(PATH, json=dict(body, stream=False))
        self.assertEqual((await r.json())["choices"][0]["text"], "true")
        await self.idle()

    async def test_read_timeout(self):
        await self.start(queue_timeout=0.08)
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", self.client.server.port
        )
        try:
            writer.write(
                b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{"
            )
            await writer.drain()
            status = await asyncio.wait_for(reader.readline(), 1)
            self.assertIn(b" 408 ", status)
        finally:
            writer.close()
            await writer.wait_closed()
        await self.idle()
        self.assertEqual(self.service.io_timeouts, 1)
        self.assertEqual(self.service.steps, 0)

    async def test_shutdown_preserves_borrowed_step_until_device_returns(self):
        await self.start()
        gate = threading.Event()
        running = threading.Event()
        observed = []

        def native(step):
            r = step.rows[0]
            before = (r.slot, tuple(r.pages))
            running.set()
            gate.wait(3)
            observed.append(before == (r.slot, tuple(r.pages)))
            return [[33]], None

        self.service.native.run = native
        try:
            r = await self.client.post(PATH, json=BODY)
            await self.wait(running.is_set)
            self.service.fail()
            text = await asyncio.wait_for(r.text(), 1)
            self.assertEqual(text.count('"finish_reason":"error"'), 1)
            self.assertTrue(self.service.queue.active)
        finally:
            gate.set()
        await self.wait(lambda: not self.service.queue.active)
        self.assertEqual(observed, [True])
        self.assertEqual(len(self.service.queue.free), 1025)

    async def test_idle_driver_drops_previous_request_controls(self):
        await self.start()
        refs = []

        def native(step):
            refs.append(weakref.ref(step.rows[0].control))
            return [[33]], None

        self.service.native.run = native
        r = await self.client.post(
            PATH, json=dict(BODY, stream=False, frequency_penalty=0.3, max_tokens=1)
        )
        await r.read()
        await self.idle()
        self.assertTrue(refs)
        self.assertTrue(all(ref() is None for ref in refs))

    async def test_trace_reads_verified_span_before_cleanup(self):
        await self.start(size=16)
        self.service.trace = True
        with patch("sys.stdout", new_callable=io.StringIO) as trace:
            result = await self.client.post(
                PATH, json=dict(BODY, stream=False, max_tokens=4)
            )
            body = await result.json()
        self.assertEqual(result.status, 200)
        self.assertEqual(body["choices"][0]["text"], "BBBB")
        shapes = [
            line.split(",")
            for line in trace.getvalue().splitlines()
            if line.startswith("shape,")
        ]
        self.assertEqual(len(shapes), 3)
        self.assertTrue(all(fields[8:10] == ["1", "1"] for fields in shapes))
        self.service.trace = False
        await self.healthy()
        await self.idle()

    async def test_full_queue_at_shutdown(self):
        await self.start(size=1)
        event, resume = asyncio.Event(), asyncio.Event()
        with self.blocked_write(event, resume):
            r = await self.client.post(PATH, json=BODY, headers={"X-Pause": "1"})
            await asyncio.wait_for(event.wait(), 1)
            # Simulate failure with a saturated output queue.
            active = next(iter(self.service.queue.active.values()))
            if active.replies.empty():
                active.replies.put_nowait(([34], None, None, None))
            self.service.fail()
            resume.set()
            text = await r.text()
            self.assertIn('"type":"model_error"', text)
            self.assertEqual(text.count("[DONE]"), 1)
        await self.wait(lambda: self.driver.done() and not self.service.queue.active)
        self.assertFalse(self.service.queue.prefix.live)
        self.assertEqual(len(self.service.queue.free), 1025)
        self.assertEqual((await self.client.get("/health")).status, 503)
