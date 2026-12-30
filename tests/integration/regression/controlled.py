"""Fault isolation: only a synthetic device interface in a separate test process."""

import asyncio, ctypes as ct, json, os, threading, time, traceback
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestServer
from tokenizers.decoders import DecodeStream
from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.engine.runtime import Input, Runtime
from qweninfer.api.server import Service
from qweninfer.engine.scheduler import TOKEN_COUNT, WIDTH, SLOTS, Request, Step, Queue
from helpers import call, cases, chat, COMP, CHAT, output, record_case, tokens

front = Frontend(Path(os.environ["MODEL_DIR"]))
tok = front.tokens


def enc(s):
    return tok.encode(s, add_special_tokens=False).ids


def chars(s):
    return sum((enc(c) for c in s), [])


def options(width=7):
    return SimpleNamespace(pages=1025, width=width, chunk=18432, prefix_checkpoints=3)


class Stub:
    revision = "fixture"

    def __init__(self):
        self.script = []
        self.seq = []
        self.take = 7
        self.reload_gate = threading.Event()
        self.reload_started = threading.Event()

    def reload(self):
        self.reload_started.set()
        self.reload_gate.wait(5)
        return False

    def run(self, step):
        if self.script:
            v = self.script.pop(0)
            if isinstance(v, Exception):
                raise v
            return v, None
        ids = []
        for r, w in zip(step.rows, step.lengths()):
            begin = len(r.out)
            if self.seq:
                ids.append(
                    self.seq[begin : begin + (1 if step.prefill else min(w, self.take))]
                )
            else:
                ids.append([17] * (1 if step.prefill else min(w, self.take)))
        return ids, (ct.c_uint16 * 248320)() if step.rows[0].logprobs else None


@asynccontextmanager
async def fixture(dev):
    srv = Service(options(), dev, front)
    server = TestServer(srv.app(), handler_cancellation=True)
    await server.start_server()
    base = str(server.make_url("/")).rstrip("/")
    task = asyncio.create_task(srv.drive())

    async def post(path, body=None, timeout=2):
        try:
            return await asyncio.to_thread(call, path, body, base, timeout)
        except Exception as exc:
            return dict(status=-1, interrupted=type(exc).__name__)

    try:
        yield srv, post, task
    finally:
        if isinstance(dev, Stub):
            dev.reload_gate.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await server.close()


async def api():
    async with fixture(Stub()) as (s, post, task):
        for tag, path, body, expect in cases():
            result = await post(path, body)
            record_case(tag, path, body, expect, result)
            if task.done():
                raise RuntimeError(str(task.exception()))
        good = await post(COMP, tokens(2))
        output(
            "A.recovery",
            "2xx and no in-flight work after preceding input errors",
            good["status"] == 200 and not s.queue.active and not s.queue.pending,
            remaining=len(s.queue.active),
        )


async def stream():
    d = Stub()
    async with fixture(d) as (s, post, task):
        patterns = [
            ("ascii", chars("ABCDE"), None),
            ("cjk", chars("机器人汉字你好"), None),
            ("emoji", enc("A🧪👍🏽𠮷B"), None),
            ("combining", chars("Cafe\\u0301"), None),
            ("nul", chars("A\x00B"), None),
            ("truncated", enc("A🧪")[:-1], None),
            ("literal_replacement", enc("A�"), None),
            ("replacement_middle", enc("A�B"), None),
            ("stop_cross", chars("goSTOPtail"), "STOP"),
            ("stop_inside", enc("A Chinese word"), "ine"),
            ("stop_emoji", chars("你🧪好结束more"), "🧪好"),
            ("stop_multi", chars("okABCDtailEND"), ["END", "ABC"]),
            ("stop_partial", chars("helloSTO"), "STOP"),
            ("stop_first", chars("ENDxyz"), "END"),
            ("stop_overlap", chars("aabaabab"), ["abab", "aabab"]),
            ("stop_double", chars("ABABABB"), "ABABB"),
            ("stop_chinese", chars("甲乙停止尾"), "停止"),
            ("stop_prefixes", chars("okSTOPtail"), ["STOP", "ST"]),
            ("filtered", enc("A") + [248046] + enc("B"), None),
        ]
        for tag, ids, stop in patterns:
            expected = tok.decode(ids, skip_special_tokens=True)
            parts = (
                stop if isinstance(stop, list) else ([stop] if stop is not None else [])
            )
            matches = [expected.index(z) for z in parts if z in expected]
            expected = expected[: min(matches)] if matches else expected
            for take in (1, 7):
                d.seq = ids
                d.take = take
                for path in (COMP, CHAT):
                    body = tokens(len(ids)) if path == COMP else chat("test", len(ids))
                    body["ignore_eos"] = True
                    if stop is not None:
                        body["stop"] = stop
                    for streaming in [False, True]:
                        v = await post(
                            path,
                            dict(
                                body,
                                stream=streaming,
                                stream_options={"include_usage": True},
                            ),
                        )
                        ok = (
                            v.get("text") == expected
                            and v.get("finish") == ["stop" if matches else "length"]
                            and (
                                not streaming
                                or (
                                    v.get("usage_events") == v.get("done") == 1
                                    and v.get("done_last")
                                )
                            )
                        )
                        output(
                            f"S.{tag}.{take}.{path.split('/')[-2]}.{int(streaming)}",
                            "exact text, finish and terminal event",
                            ok,
                            expected_text=expected,
                            text=v.get("text"),
                            done=v.get("done"),
                            status=v["status"],
                            finish=v.get("finish"),
                            usage=v.get("usage", {}).get("completion_tokens"),
                            length=len(ids),
                        )
        for skip in (False, True):
            d.seq = enc("A") + [248046] + enc("B")
            d.take = 7
            r = await post(COMP, dict(tokens(3), stream=True, skip_special_tokens=skip))
            expected = tok.decode(d.seq[:2], skip_special_tokens=skip)
            output(
                f"S.eos.{skip}",
                "terminate at EOS, no trailing characters",
                r.get("text") == expected and r.get("finish") == ["stop"],
                text=r.get("text"),
                expected_text=expected,
            )
        d.seq = chars("XENDmore")
        for take in [1, 7]:
            d.take = take
            r = await post(
                COMP,
                dict(
                    tokens(len(d.seq)),
                    stop="END",
                    stream=True,
                    stream_options={"include_usage": True},
                ),
            )
            output(
                f"S.usage.{take}",
                "no token after completed stop word counted",
                r.get("usage", {}).get("completion_tokens") == 4,
                text=r.get("text"),
                count=r.get("usage", {}).get("completion_tokens"),
                end_position=4,
            )
        d.seq = chars("ABCDEF")
        for tag, stop in [
            ("empty", ""),
            ("member", [""]),
            ("suffix", ["DE", "ABCDEF"]),
        ]:
            r = await post(COMP, dict(tokens(6), stop=stop))
            output(
                "S.ambiguous." + tag,
                "reject empty stops or stop at first completed match",
                r["status"] == 400 if tag != "suffix" else r.get("text") == "ABC",
                status=r["status"],
                text=r.get("text"),
                finish=r.get("finish"),
            )


class Raw:
    # ABI-level fake: exercise unmodified Runtime.run/prepare, including -1 padding.
    def __init__(self, raw, preview=24):
        self.raw = raw
        self.preview = preview

    def execute(self, ptr, pages, result, logits, media):
        x = ct.cast(ptr, ct.POINTER(Input)).contents
        if x.prefill:
            result[0] = 32
        elif self.raw is not None:
            for j, v in enumerate(self.raw):
                result[j] = v
        result[WIDTH * SLOTS] = self.preview


async def failures():
    for name, raw in [
        ("valid_tail", [33, 34, -1, -1, -1, -1, -1]),
        ("hole", [33, -1, 34, -1, -1, -1, -1]),
        ("negative", [33, -2, 34, -1, -1, -1, -1]),
        ("negative_head", [-9, 33, 34, -1, -1, -1, -1]),
        ("unwritten", None),
        ("empty", [-1] * 7),
        ("out_of_vocab", [33, TOKEN_COUNT, -1, -1, -1, -1, -1]),
        ("padding_only", [-1, 33, -1, -1, -1, -1, -1]),
        ("beyond_limit", [33, 34, TOKEN_COUNT, -1, -1, -1, -1]),
    ]:
        for stream in (False, True):
            dev = Runtime.__new__(Runtime)
            dev.lib = Raw(raw)
            dev.revision = "raw"
            async with fixture(dev) as (service, post, task):
                v = await post(COMP, dict(tokens(3), stream=stream), 0.55)
                await asyncio.sleep(0.005)
                died = task.done()
                finish = v.get("finish")
                valid = name in ("valid_tail", "beyond_limit")
                explicit = v["status"] == 500 or finish == ["error"]
                output(
                    f"X.{name}.{int(stream)}",
                    "ABC"
                    if valid
                    else "explicit failure, no success with corrupted span",
                    (v.get("text") == "ABC" and finish == ["length"])
                    if valid
                    else explicit,
                    raw=raw,
                    status=v["status"],
                    text=v.get("text"),
                    finish=finish,
                    transport=v.get("interrupted") or v.get("incomplete"),
                    task_exception=str(task.exception()) if died else None,
                    errors=v.get("errors"),
                )
    for name, seq in [
        ("driver_exception", [RuntimeError("simulated backend failure")]),
        ("decode_exception", [[[32]], RuntimeError("simulated decode failure")]),
        ("extra_results", [[[32]], [[33] * 8]]),
        ("missing_row", [[[32]], []]),
        ("invalid_prefill_id", [[[TOKEN_COUNT]]]),
    ]:
        dev = Stub()
        dev.script = seq
        async with fixture(dev) as (s, post, task):
            r = await post(COMP, dict(tokens(3), prompt=[17] * 385), 0.5)
            await asyncio.sleep(0.01)
            h = await post("/health")
            output(
                "X.control." + name,
                "request explicitly failed",
                r["status"] == 500 or r.get("finish") == ["error"],
                status=r["status"],
                transport=r.get("interrupted"),
                active=len(s.queue.active),
                health=h["status"],
                driver_error=str(task.exception()) if task.done() else None,
                entries=len(s.queue.prefix.entries),
            )
            if not task.done() and name == "invalid_prefill_id":
                r = await post(COMP, dict(tokens(1), prompt=[17] * 385))
                hit = r["usage"]["prompt_tokens_details"]["cached_tokens"]
                output(
                    "P.after_invalid",
                    "failed first output should not expose unverified cache state",
                    hit == 0,
                    cached=hit,
                    status=r["status"],
                    note="synthetic head error, does not demonstrate invalid KV",
                )
    # An invalid hint can survive the Python ABI boundary. The target still checks draft words.
    dev = Runtime.__new__(Runtime)
    dev.lib = Raw([33, -1, -1, -1, -1, -1, -1], TOKEN_COUNT + 8)
    r = Request([12], 8)
    r.slot = 0
    r.done = 1
    r.out = [32]
    r.pages = [0]
    r.uploaded = 1
    v, _ = dev.run(Step((r,), False, 7, True))
    output(
        "X.hint",
        "out of range hint detected",
        r.hint < TOKEN_COUNT,
        hint=r.hint,
        returned=v,
        observed_bad_answer=False,
    )


async def reloading():
    d = Stub()
    async with fixture(d) as (s, post, task):
        s.reload()
        assert await asyncio.to_thread(d.reload_started.wait, 2)
        waiting = asyncio.create_task(post(COMP, tokens(3)))
        for _ in range(60):
            if s.held:
                break
            await asyncio.sleep(0.01)
        h = await post("/health")
        busy = await post("/reset_prefix_cache", {})
        held = len(s.held)
        d.reload_gate.set()
        r = await waiting
        info = await post("/health")
        output(
            "H.reload",
            "request held, reset busy, previous revision serves after failed update",
            held == 1
            and busy["status"] == 409
            and r["status"] == 200
            and not info["body"]["last_update"]["ok"]
            and not task.done(),
            held=held,
            reset=busy["status"],
            updating=h["body"]["updating"],
            health=h["status"],
            response=r["status"],
            post_health=info["body"],
        )
    d = Stub()
    async with fixture(d) as (s, post, task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        h = await post("/health")
        output(
            "H.no_supervisor",
            "dead drive should not be ready in fixture",
            h["status"] != 200,
            status=h["status"],
            driver_done=task.done(),
            note="Service.app alone. See separate production supervisor test.",
        )


async def main():
    for f in [api, stream, failures, reloading]:
        try:
            await f()
        except Exception:
            output(
                "HARNESS." + f.__name__,
                "test completed",
                False,
                trace=traceback.format_exc(),
            )


if __name__ == "__main__":
    asyncio.run(main())
