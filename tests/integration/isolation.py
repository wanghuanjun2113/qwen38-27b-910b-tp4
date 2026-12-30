"""Verify tool failure containment and delivery to mixed clients in one decode batch.

The HTTP stack and scheduler are real. The backend returns synthetic, already
verified spans for each request, with IDs from the deployed tokenizer.
"""

import asyncio
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from aiohttp.test_utils import TestClient, TestServer

from qweninfer.models.qwen38.tokenizer import encode
from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.api.server import Service

ENDPOINT = "/v1/chat/completions"


class Batch:
    revision = "fixture"

    def __init__(self):
        self.ids = {}
        self.release = threading.Event()
        self.max_rows = 0
        self.mixed = 0

    def run(self, step):
        if not self.release.wait(timeout=10):
            raise RuntimeError("client admission stalled")
        rows = []
        kinds = set()
        for r, w in zip(step.rows, step.lengths(), strict=True):
            i = int(r.cache_salt)
            data = self.ids[i]
            pos = len(r.out)
            count = 1 if step.prefill else min(w, 3)
            rows.append(data[pos : pos + count])
            kinds.add(i % 4)
        if not step.prefill:
            self.max_rows = max(self.max_rows, len(rows))
            self.mixed += int(len(kinds) == 4)
        return rows, None


def spec(kind):
    return [
        {
            "type": "function",
            "function": {
                "name": "read_value",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "required": ["v"],
                    "additionalProperties": False,
                    "properties": {"v": {"type": kind}},
                },
            },
        }
    ]


def build(i):
    val = str(100 + i)
    body = dict(
        messages=[{"role": "user", "content": f"Request {i}"}],
        cache_salt=str(i),
        stream=(i // 4) % 2 == 0,
        max_tokens=320,
        chat_template_kwargs={"enable_thinking": False},
    )
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    if i % 4 == 0:
        return body, "ordinary " * 65 + val
    body.update(
        tools=spec("integer" if i % 4 == 1 else "string"),
        parallel_tool_calls=(i // 8) % 2 == 0,
    )
    name = "missing" if i % 4 == 3 else "read_value"
    return body, (
        "context " * 64 + f"\n<tool_call>\n<function={name}>\n"
        f"<parameter=v>\n{val}\n</parameter>\n</function>\n</tool_call>"
    )


async def send(client, i, body, raw):
    resp = await client.post(ENDPOINT, json=body)
    if body["stream"]:
        assert resp.status == 200
        data = [
            line[6:]
            for line in (await resp.text()).splitlines()
            if line.startswith("data: ")
        ]
        assert data.count("[DONE]") == 1 and data[-1] == "[DONE]"
        parts = list(map(json.loads, data[:-1]))
        assert len({part["id"] for part in parts}) == 1
        choices = [c for p in parts for c in p["choices"]]
        end = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        assert len(end) == 1
        if i % 4 == 3:
            assert (
                end == ["error"] and parts[-1]["error"]["type"] == "invalid_tool_call"
            )
            return "error", None
        assert (
            parts[-1]["choices"] == [] and parts[-1]["usage"]["completion_tokens"] > 0
        )
        if i % 4 == 0:
            assert (
                end == ["stop"]
                and "".join(c["delta"].get("content", "") for c in choices) == raw
            )
            return "ordinary", None
        entries = [d for c in choices for d in c["delta"].get("tool_calls", [])]
        assert end == ["tool_calls"] and {d["index"] for d in entries} == {0}
        value = json.loads("".join(d["function"]["arguments"] for d in entries))["v"]
        ident = entries[0]["id"]
    else:
        data = await resp.json()
        if i % 4 == 3:
            assert resp.status == 502 and data["error"]["type"] == "invalid_tool_call"
            return "error", None
        assert resp.status == 200
        choice = data["choices"][0]
        if i % 4 == 0:
            assert (
                choice["finish_reason"] == "stop"
                and choice["message"]["content"] == raw
            )
            return "ordinary", None
        assert choice["finish_reason"] == "tool_calls"
        (call,) = choice["message"]["tool_calls"]
        ident = call["id"]
        value = json.loads(call["function"]["arguments"])["v"]
    assert value == (100 + i if i % 4 == 1 else str(100 + i)), (i, value)
    return type(value).__name__, ident


async def main():
    model = Path(os.getenv("MODEL_DIR", "/model"))
    front, backend = Frontend(model), Batch()
    service = Service(SimpleNamespace(pages=1025, width=32, chunk=4096), backend, front)
    client = TestClient(TestServer(service.app()))
    await client.start_server()
    driver = asyncio.create_task(service.drive())
    clients = []
    try:
        for i in range(32):
            body, raw = build(i)
            backend.ids[i] = encode(front.tokens, raw) + [248046]
            clients.append(asyncio.create_task(send(client, i, body, raw)))
        for _ in range(600):
            if len(service.queue.active) + len(service.queue.pending) == 32:
                break
            await asyncio.sleep(0.01)
        backend.release.set()
        results = await asyncio.gather(*clients)
        counts = Counter(k for k, _ in results)
        assert counts == dict(error=8, ordinary=8, int=8, str=8)
        assert len({key for _, key in results if key}) == 16
        assert backend.mixed and backend.max_rows >= 4
        assert (
            not driver.done()
            and len(service.queue.free) == 1025
            and service.inflight == 0
        )
        assert (await client.get("/health")).status == 200
        print(
            json.dumps(
                dict(
                    ok=True,
                    counts=counts,
                    max_rows=backend.max_rows,
                    shared_decode_steps=backend.mixed,
                    free_pages=len(service.queue.free),
                )
            )
        )
    finally:
        backend.release.set()
        await client.close()
        driver.cancel()
        await asyncio.gather(driver, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
