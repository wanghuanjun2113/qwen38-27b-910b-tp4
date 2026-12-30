import asyncio
import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from engine.frontend import Frontend
from engine.server import Service
from engine.vision import PAD, prepare_images, resize


def data_image():
    b = io.BytesIO()
    Image.new("RGB", (320, 256), (5, 129, 246)).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


class Backend:
    """HTTP/queue fixture only. Returns a known token stream, never used to benchmark."""

    revision = "a"

    def run(self, step):
        time.sleep(0.002)
        n = 1 if step.prefill else step.width
        return [[17] * n for r in step.rows], None

    def reload(self):
        self.revision = "b"
        return True


class TestAPI(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.getenv("MODEL_DIR", "/model"))
        if not root.exists():
            root = Path(__file__).resolve().parents[3] / "reference/sdk"
        cls.front = Frontend(root)

    async def asyncSetUp(self):
        self.s = Service(SimpleNamespace(pages=4096, width=4, chunk=32, single_tenant=True), Backend(), self.front)
        self.client = TestClient(TestServer(self.s.app()))
        await self.client.start_server()
        self.task = asyncio.create_task(self.s.drive())

    async def asyncTearDown(self):
        await self.client.close()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def test_prompt(self):
        body = dict(
            messages=[dict(role="user", content="what is 2 + 2?")],
            chat_template_kwargs={"enable_thinking": False},
        )
        res = await self.client.post("/tokenize", json=body)
        self.assertEqual(
            (await res.json())["tokens"],
            [
                248045,
                846,
                198,
                12195,
                369,
                220,
                17,
                478,
                220,
                17,
                30,
                248046,
                198,
                248045,
                74455,
                198,
                248068,
                271,
                248069,
                271,
            ],
        )
        body.pop("chat_template_kwargs")
        self.assertEqual(self.front.prompt(body)[0][-2:], [248068, 198])
        body.update(stream=True, stream_options={"include_usage": True}, max_tokens=6, ignore_eos=True)
        res = await self.client.post("/v1/chat/completions", json=body)
        raw = [line[6:] for line in (await res.text()).splitlines() if line.startswith("data: ")]
        self.assertEqual(raw.pop(), "[DONE]")
        usage = json.loads(raw.pop())["usage"]
        self.assertEqual(usage["completion_tokens"], 6)
        self.assertEqual("".join(json.loads(x)["choices"][0]["delta"]["content"] for x in raw), "222222")
        self.assertEqual(json.loads(raw[-1])["choices"][0]["finish_reason"], "length")

    async def test_batch_and_reload(self):
        async def request(n):
            r = await self.client.post("/v1/completions", json=dict(prompt=[9] * n, max_tokens=9))
            self.assertEqual(r.status, 200)
            result = await r.json()
            self.assertEqual(result["choices"][0]["text"], "2" * 9)
            self.assertEqual(result["usage"]["total_tokens"], n + 9)

        tasks = [asyncio.create_task(request(n)) for n in range(1, 36)]
        while not self.s.queue.active:
            await asyncio.sleep(0.001)
        self.s.reload()
        tasks.append(asyncio.create_task(request(44)))
        await asyncio.gather(*tasks)
        self.assertEqual(self.s.native.revision, "b")
        self.assertTrue(self.s.last_update["ok"])
        self.assertEqual(len(self.s.queue.free), 4096)
        self.assertIn("generation_tokens_total 324", self.s.queue.metrics())

    async def test_late_policy_failure_restores_previous_selection(self):
        from unittest.mock import patch

        prior = self.s.policy_id

        def faulty(remaining, accepted, due, chunk, width):
            if remaining:
                return "prefill", min(remaining, chunk)
            if accepted and accepted[0] > 1:
                return "decode", 0
            return "decode", width

        with patch("engine.server.policy_snapshot", return_value=("bad", faulty)):
            self.s.reload()
            while self.s.updating:
                await asyncio.sleep(0.001)
        reply = await asyncio.wait_for(
            self.client.post("/v1/completions", json={"prompt": "test", "max_tokens": 12}), 1
        )
        self.assertEqual(reply.status, 200)
        self.assertEqual((await reply.json())["choices"][0]["text"], "2" * 12)
        self.assertEqual(self.s.policy_id, prior)
        self.assertFalse(self.s.last_update["ok"])
        self.assertFalse(self.task.done())

    async def test_cached_usage_and_reset(self):
        from engine.schedule import Queue

        self.s.queue = Queue(1025, 4, 1024, 3)
        payload = {"prompt": [31] * 513, "max_tokens": 9}
        for salt, hits in [("abc", 0), ("abc", 512), ("xyz", 0)]:
            res = await self.client.post("/v1/completions", json={**payload, "cache_salt": salt})
            data = await res.json()
            self.assertEqual(data["usage"]["prompt_tokens_details"]["cached_tokens"], hits)
            self.assertEqual(data["usage"]["prompt_tokens"], 513)
            self.assertEqual(data["choices"][0]["text"], "2" * 9)
        stats = await self.client.get("/metrics")
        self.assertIn("prefix_cache_hits_total 512", await stats.text())
        self.s.held.append(None)
        busy = await self.client.post("/reset_prefix_cache")
        self.assertEqual(busy.status, 409)
        self.s.held.clear()
        clear = await self.client.post("/reset_prefix_cache")
        self.assertEqual(clear.status, 200)
        self.assertEqual(len(self.s.queue.free), 1025)
        await self.client.post("/v1/completions", json=payload)
        self.assertTrue(self.s.queue.prefix.entries)
        self.s.reload()
        while self.s.updating:
            await asyncio.sleep(0.001)
        self.assertFalse(self.s.queue.prefix.entries)

    async def test_sampling_request(self):
        from unittest.mock import patch
        from engine.schedule import Sampling

        with patch.object(self.s.native, "run", wraps=self.s.native.run) as call:
            for endpoint, prompt in [
                ("completions", {"prompt": [1]}),
                ("chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
            ]:
                response = await self.client.post(
                    "/v1/" + endpoint,
                    json={
                        **prompt,
                        "top_k": 24,
                        "top_p": 0.91,
                        "temperature": 0.8,
                        "seed": -1,
                        "max_tokens": 2,
                    },
                )
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    call.call_args.args[0].rows[0].sampling, Sampling(0.8, 0.91, 24, -1)
                )

    async def test_bad_request(self):
        for body in (
            dict(prompt="ok", temperature=-1),
            dict(prompt="ok", temperature=float("nan")),
            dict(prompt="ok", temperature=True),
            dict(prompt="ok", top_p=0),
            dict(prompt="ok", top_p=1.01),
            dict(prompt="ok", top_k=-2),
            dict(prompt="ok", top_k=248078),
            dict(prompt="ok", top_k=1.5),
            dict(prompt="ok", seed=2**63),
            dict(prompt="ok", n=2),
            dict(prompt=[]),
            dict(prompt=[1], max_tokens=131072),
        ):
            res = await self.client.post("/v1/completions", json=body)
            self.assertEqual(res.status, 400)

    async def test_corrupt_image_is_rejected_before_admission(self):
        b = base64.b64decode(data_image().split(",", 1)[1])
        damaged = b[: len(b) // 2]
        with Image.open(io.BytesIO(damaged)) as img:
            self.assertEqual(img.size, (320, 256))
        url = "data:image/png;base64," + base64.b64encode(damaged).decode()
        message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
        response = await self.client.post("/v1/chat/completions", json={"messages": [message]})
        self.assertEqual(response.status, 400)
        self.assertEqual(self.s.steps, 0)
        self.assertEqual(len(self.s.queue.free), 4096)

    async def test_invalid_prediction_is_not_a_success(self):
        from unittest.mock import patch

        with patch.object(self.s.native, "run", return_value=([[248077]], None)):
            bad = await self.client.post("/v1/completions", json={"prompt": "test", "max_tokens": 1})
            self.assertEqual(bad.status, 500)
            sse = await self.client.post(
                "/v1/completions", json={"prompt": "test", "max_tokens": 1, "stream": True}
            )
            self.assertIn('"finish_reason":"error"', await sse.text())
        self.assertEqual(len(self.s.queue.free), 4096)
        self.assertIn("invalid_tokens_total 2", self.s.queue.metrics())
        ok = await self.client.post("/v1/completions", json={"prompt": "test", "max_tokens": 1})
        self.assertEqual(ok.status, 200)

    async def test_multimodal(self):
        content = [{"type": "text", "text": "Compare."}]
        for i in range(5):
            content.extend(
                [
                    {"type": "image_url", "image_url": {"url": data_image()}},
                    {"type": "text", "text": str(i)},
                ]
            )
        ids, media = self.front.prompt(dict(messages=[dict(role="user", content=content)]))
        self.assertEqual(ids.count(PAD), 5 * 80)
        self.assertEqual(media.delta, 5 * (10 - 80))
        self.assertTrue(np.array_equal(media.positions[-1], np.full(3, len(ids) + media.delta - 1)))
        image = media.images[0]
        k = image.offset
        self.assertEqual(media.positions[k + 79].tolist(), [k, k + 7, k + 9])
        self.assertTrue(np.all(media.positions[k + 80] == k + 10))

        class Inspect:
            def encode_image(self, pic):
                self.n = pic._obj.patches

        fake = Inspect()
        image.encode(np.zeros((48, 48, 1152), np.float32), fake)
        self.assertEqual(fake.n, 320)
        self.assertEqual(image.features.shape, (80, 5120))
        view = media.view(k + 10, k + 20, None)
        self.assertEqual((view.count, view.spans[0].count, view.spans[0].offset), (1, 10, 0))
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "pic.png"
            target.write_bytes(base64.b64decode(data_image().split(",")[1]))
            local, info = prepare_images([1, PAD, 2], [target.as_uri()], Path(d))
            self.assertEqual(len(local), 82)
            with self.assertRaises(ValueError):
                prepare_images([1, PAD, 2], [target.as_uri()], Path(d) / "sub")
        with self.assertRaises(ValueError):
            prepare_images([1, PAD, 2], ["https://invalid.test/"], None)
        self.assertEqual(resize(1024, 1024), (1024, 1024))
