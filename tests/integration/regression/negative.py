"""Repeat fault injections at the HTTP and runtime boundaries."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestServer
from controlled import Raw, api, fixture, front, options, reloading, stream
from helpers import COMP, call, health, output, tokens
from property import Block, differential

from qweninfer.api import server
from qweninfer.engine.runtime import Runtime
from qweninfer.engine.scheduler import TOKEN_COUNT


async def raw_outputs():
    for name, values in [
        ("positive", [33, 34, -1, -1, -1, -1, -1]),
        ("hole", [33, -1, 34, -1, -1, -1, -1]),
        ("negative", [33, -2, 34, -1, -1, -1, -1]),
        ("negative_head", [-9, 33, 34, -1, -1, -1, -1]),
        ("unwritten", None),
        ("empty", [-1] * 7),
        ("bad_id", [33, TOKEN_COUNT, -1, -1, -1, -1, -1]),
        ("leading_pad", [-1, 33, -1, -1, -1, -1, -1]),
        ("bad_tail", [33, 34, TOKEN_COUNT, -1, -1, -1, -1]),
        ("invalid_hint", [33, 34, -1, -1, -1, -1, -1]),
    ]:
        for streaming in (False, True):
            dev = Runtime.__new__(Runtime)
            dev.lib = Raw(
                values, preview=TOKEN_COUNT + 8 if name == "invalid_hint" else 24
            )
            dev.revision = "injected"
            async with fixture(dev) as (s, post, task):
                x = await post(COMP, dict(tokens(3), stream=streaming))
                if name == "positive":
                    ok = x.get("text") == "ABC" and x.get("finish") == ["length"]
                elif streaming:
                    ok = (
                        x.get("finish") == ["error"]
                        and x["errors"]
                        and x["done"] == 1
                        and x["text"] in ("", "A")
                    )
                else:
                    ok = x["status"] == 500
                output(
                    f"X.{name}.{streaming}",
                    "valid control or explicit failure",
                    ok,
                    response=x,
                )


async def load():
    d = Block()
    service = server.Service(options(), d, front)
    http = TestServer(service.app(), handler_cancellation=True)
    await http.start_server()
    driver = asyncio.create_task(service.drive())
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=120)
    ) as session:

        async def job(i):
            async with session.post(
                http.make_url(COMP), json=dict(tokens(1), prompt=[32 + i])
            ) as r:
                await r.read()
                return r.status

        jobs = [asyncio.create_task(job(0))]
        try:
            assert await asyncio.to_thread(d.enter.wait, 2)
            jobs.extend(asyncio.create_task(job(i + 1)) for i in range(96))
            for i in range(200):
                if (
                    len(service.queue.pending) == 63
                    and len([j for j in jobs if j.done()]) == 33
                ):
                    break
                await asyncio.sleep(0.01)
            queue = len(service.queue.pending)
            async with session.get(http.make_url("/health")) as h:
                full = h.status
            refused = [j.result() for j in jobs if j.done()]
            waiting = [j for j in jobs[1:] if not j.done()]
            for j in waiting[:48]:
                j.cancel()
            await asyncio.gather(*waiting[:48], return_exceptions=True)
            for _ in range(100):
                if len(service.queue.pending) == 15:
                    break
                await asyncio.sleep(0.01)
            left = len(service.queue.pending)
            d.release.set()
            finished = await asyncio.gather(jobs[0], *waiting[48:])
            output(
                "B.limit",
                "97 total = 33 rejected, 48 cancelled, 16 completed",
                queue == 63
                and left == 15
                and refused == [429] * 33
                and finished == [200] * 16
                and full == 503
                and not service.queue.pending
                and not service.queue.active
                and service.steps == 16,
                waiting=queue,
                rejected=len(refused),
                after_cancel=left,
                finished=len(finished),
                health_full=full,
                steps=service.steps,
            )
        finally:
            d.release.set()
            driver.cancel()
            await asyncio.gather(driver, return_exceptions=True)
            await http.close()


def child(mode, port):
    class Backend:
        revision = "simulated"

        def __init__(self, args):
            pass

        def start(self):
            pass

        def watch_failures(self, fd):
            self.fd = fd

        def run(self, step):
            if mode == "hold" and step.prefill:
                time.sleep(2.4)
            if not step.prefill:
                if mode == "pipe":
                    os.write(self.fd, b"G")
                    time.sleep(0.3)
                if mode == "empty":
                    return [[]], None
                if mode == "raise":
                    raise RuntimeError("simulated asynchronous backend failure")
                if mode == "missing":
                    return [], None
                if mode == "extra":
                    return [[33] * 8], None
            return [[32]], None

        def close(self):
            pass

    a = SimpleNamespace(
        model=Path(os.environ["MODEL_DIR"]),
        media_root=None,
        pages=1025,
        width=7,
        chunk=18432,
        port=port,
        trace=False,
        prefix_checkpoints=2,
        health_timeout=0.25,
    )
    with patch.object(server, "Runtime", Backend):
        asyncio.run(server.serve(a))


def lifecycle(mode):
    import concurrent.futures as futures

    with closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with open(Path(os.environ["OUT"]) / f"child-{mode}.log", "w") as f:
        proc = subprocess.Popen(
            [sys.executable, "-Bu", __file__, mode, str(port)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(200):
                try:
                    if health(url)["status"] == 200:
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("not ready")
            with futures.ThreadPoolExecutor(1) as pool:
                reply = pool.submit(call, COMP, dict(tokens(3), stream=True), url, 6)
                if mode == "hold":
                    time.sleep(0.65)
                    blocked = health(url)
                    live = call("/live", url=url)
                    admission = call(COMP, tokens(1), url)
                result = reply.result(timeout=8)
            if mode == "hold":
                ready = health(url)
                ok = (
                    blocked["status"] == 503
                    and live["status"] == 200
                    and ready["status"] == 200
                    and admission["status"] == 503
                    and result.get("done") == 1
                )
                output(
                    "H.hold",
                    "503 during delay then recover",
                    ok,
                    ready=ready["status"],
                    blocked=blocked["body"],
                    live=live["status"],
                    admission=admission["status"],
                )
            else:
                proc.wait(timeout=5)
                ok = (
                    proc.returncode != 0
                    and result.get("finish") == ["error"]
                    and len(result.get("errors", [])) == 1
                    and result.get("done") == 1
                )
                output(
                    "H." + mode,
                    "supervisor explicit SSE error, DONE, nonzero exit",
                    ok,
                    result=result,
                    exit_status=proc.returncode,
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=6)


async def run():
    for fn in [api, stream, raw_outputs, reloading, differential, load]:
        await fn()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1], int(sys.argv[2]))
    else:
        asyncio.run(run())
        for mode in ["hold", "raise", "empty", "missing", "extra", "pipe"]:
            lifecycle(mode)
