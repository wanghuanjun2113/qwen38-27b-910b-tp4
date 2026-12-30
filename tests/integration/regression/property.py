"""Deterministic stream checks and bounded local-only load observation with a synthetic device."""

import asyncio, threading, random
from aiohttp import ClientSession, TCPConnector
from aiohttp.test_utils import TestServer
from controlled import Stub, front, fixture, chars, tok, enc, options
from qweninfer.api.server import Service
from helpers import output, COMP, tokens


async def differential():
    rand = random.Random(12030)
    d = Stub()
    async with fixture(d) as (service, post, driver):
        for i in range(90):
            a = [
                "中",
                "文",
                "𠮷",
                "ᄀ",
                "é",
                "🧪",
                "👍🏽",
                "\\",
                "x",
                "a",
                "\\n",
                "a",
                "B",
                "🀄",
                "é",
                "e\u0301",
                "ü",
                "🙂",
                "苹",
                "A",
                "/",
                " ",
                "。",
            ]
            s = "".join(rand.choices(a, k=rand.randint(5, 19)))
            d.seq = enc(s)
            full = tok.decode(d.seq)
            if i % 3 == 0:
                stop = None
            elif i % 3 == 1:
                j = rand.randrange(len(full))
                stop = full[j : j + rand.randint(1, 6)]
            else:
                stop = full[-3:] + "🟪"
            expected = full.split(stop, 1)[0] if stop is not None else full
            result = []
            for d.take in [1, 7]:
                rr = await post(
                    COMP,
                    dict(
                        tokens(len(d.seq)),
                        stop=stop,
                        stream=True,
                        stream_options=dict(include_usage=True),
                    ),
                )
                result.append(
                    [
                        rr.get("text"),
                        rr.get("done"),
                        rr.get("finish"),
                        rr.get("usage_events"),
                    ]
                )
            finish = "stop" if stop and stop in full else "length"
            output(
                f"S.diff.{i}",
                "full tokenizer decode and earliest stop",
                all(r == [expected, 1, [finish], 1] for r in result),
                tokens=len(d.seq),
                expected_text=expected,
                stop=stop,
                actual=result,
            )
        for i, (stops, s) in enumerate(
            [
                (["DE", "ABCDEF"], "ABCDEFG"),
                (["ABCDEF", "DE"], "ABCDEFG"),
                (["D", "BCDEF"], "ABCDEFG"),
                (["中", "a中b"], "Xa中b"),
                (["ba", "abcd"], "xabcdbay"),
                (["ab", "abc"], "XabcY"),
                (["ab", "ba"], "Xabac"),
                (["⛴", "END"], "xyENDr"),
            ]
        ):
            d.seq = chars(s)
            results = []
            for d.take in range(1, 8):
                rr = await post(
                    COMP,
                    dict(
                        tokens(len(d.seq)),
                        stop=stops,
                        stream=True,
                        stream_options=dict(include_usage=True),
                    ),
                )
                results.append(rr.get("text"))
            output(
                f"S.segment.{i}",
                "same sequence and stops, independent of step boundaries",
                len(set(results)) == 1,
                words=stops,
                chars=s,
                results=results,
            )
        output(
            "S.diff.drained",
            "no leftover queue",
            not service.queue.active
            and not service.queue.pending
            and not driver.done(),
        )


class Block(Stub):
    def __init__(self):
        super().__init__()
        self.enter = threading.Event()
        self.release = threading.Event()

    def run(self, step):
        self.enter.set()
        self.release.wait(8)
        return super().run(step)


async def backlog():
    dev = Block()
    svc = Service(options(), dev, front)
    http = TestServer(svc.app(), handler_cancellation=True)
    await http.start_server()
    drive = asyncio.create_task(svc.drive())
    async with ClientSession(connector=TCPConnector(limit=110)) as session:

        async def req(i):
            async with session.post(
                http.make_url(COMP), json=dict(tokens(1), prompt=[32 + i])
            ) as r:
                await r.read()
                return r.status

        jobs = [asyncio.create_task(req(0))]
        try:
            assert await asyncio.to_thread(dev.enter.wait, 2)
            jobs.extend(asyncio.create_task(req(i + 1)) for i in range(96))
            for _ in range(200):
                if len(svc.queue.pending) == 96:
                    break
                await asyncio.sleep(0.01)
            n = len(svc.queue.pending)
            async with session.get(http.make_url("/health")) as h:
                info = await h.json()
            for j in jobs[1:49]:
                j.cancel()
            await asyncio.gather(*jobs[1:49], return_exceptions=True)
            await asyncio.sleep(0.2)
            cancelled = sum(int(r.cancelled) for r in svc.queue.pending)
            output(
                "B.backlog",
                "bounded observation only, 96 small requests, 1 simulated blocked call",
                n == 96,
                waiting=n,
                active=len(svc.queue.active),
                http=h.status,
                steps=info["steps"],
                cancelled_still_queued=cancelled,
                backlog_after_cancel=len(svc.queue.pending),
            )
            dev.release.set()
            res = await asyncio.wait_for(asyncio.gather(*[jobs[0], *jobs[49:]]), 10)
            output(
                "B.backlog.drained",
                "all 49 connected clients finish, cancelled jobs free",
                len(res) == 49
                and all(r == 200 for r in res)
                and not svc.queue.active
                and not svc.queue.pending,
                responses=len(res),
                steps=svc.steps,
                remaining=len(svc.queue.pending),
                free=len(svc.queue.free),
            )
        finally:
            dev.release.set()
            for j in jobs:
                j.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            drive.cancel()
            await asyncio.gather(drive, return_exceptions=True)
            await http.close()


async def main():
    await differential()
    await backlog()


if __name__ == "__main__":
    asyncio.run(main())
