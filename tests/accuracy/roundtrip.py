"""TP4 checkpoint, branch and rejection probes on generated prompts."""

import hashlib
import json
import os
import time
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from tests.integration.live import color_png

from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.engine.runtime import LIB_DIR, Runtime, prepare
from qweninfer.engine.scheduler import PAGE, Queue, Request, Step, policy_snapshot


def run(native, q, r, tag, force=False):
    q.pending.append(r)
    t = time.perf_counter()
    trace = []
    first_ms = None
    head = None
    pieces = []
    while step := q.schedule():
        if step.prefill:
            meta, _ = prepare(step)
            pieces.append(
                [
                    r.done,
                    step.width,
                    meta.restore,
                    meta.preserve,
                    meta.cut,
                    meta.fork_page,
                ]
            )
        elif force:
            step = Step((r,), False, 32, True, 2, ((0,) * 31,))
        results, logits = native.run(step)
        if step.prefill and logits is not None:
            head = bytes(logits)
        if not step.prefill and force:
            assert results[0][:-1] == [0] * (len(results[0]) - 1)
        if results[0]:
            if first_ms is None:
                first_ms = (time.perf_counter() - t) * 1000
            trace.append((len(results[0]), r.hint))
        assert all(finish != "error" for _, _, finish in q.commit(step, results))
    assert len(r.out) == r.limit and not q.active
    digest = hashlib.sha256(head).hexdigest()[:16] if head else None
    print(
        json.dumps(
            {
                "case": tag,
                "input": len(r.prompt),
                "cached": r.cached,
                "segments": pieces,
                "ttft_ms": round(first_ms, 3),
                "logits": digest,
                "tokens": len(r.out),
                "steps": len(trace),
                "sample": r.out[:7],
            }
        ),
        flush=True,
    )
    return head, r.out, trace


def main():
    parser = ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(os.getenv("CACHE_DIR", "/cache")))
    parser.add_argument("--plan", type=Path, default=LIB_DIR / "plan.so")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--eager", action="store_true")
    opts = parser.parse_args()
    a = SimpleNamespace(
        model=Path(os.getenv("MODEL_DIR", "/model")),
        cache=opts.cache,
        plan=opts.plan,
        width=32,
        pages=4096,
        prefix_checkpoints=6,
        eager=opts.eager,
        chunk=18432,
    )
    native = Runtime(a)
    front = Frontend(a.model)
    native.start()
    print(json.dumps(native.sizes), flush=True)
    q = Queue(a.pages, a.width, a.chunk, a.prefix_checkpoints)
    _, q.select = policy_snapshot(a.chunk, a.width)
    try:
        without = Queue(a.pages, a.width, a.chunk)
        without.select = q.select
        sizes = [
            1,
            127,
            128,
            129,
            168,
            255,
            256,
            513,
            819,
            820,
            821,
            1023,
            1024,
            1537,
            2047,
            2048,
            2053,
            4225,
            8427,
            16436,
            19111,
        ]
        if opts.long:
            sizes += [65588, 131071]
        for n in sizes:
            tokens = [(i * 73 + n) % 10007 for i in range(n)]
            limit = (n - 1) // PAGE * PAGE
            q.prefix.clear()

            def check(tag, prompt):
                return run(native, q, Request(prompt, 1, True, 1), tag)

            target = run(native, without, Request(tokens, 1, True, 1), "disabled")
            cold = check("cold", tokens)
            assert target == cold, ("changed prefill arithmetic", n)
            assert cold[0] and len(cold[0]) == 248320 * 2
            start = q.counters["prefix_cache_hits"]
            warm = check("repeat", tokens)
            assert q.counters["prefix_cache_hits"] - start == limit
            assert warm == cold, ("repeated logits", n)
            if not limit:
                continue
            fork = tokens.copy()
            fork[limit] += 1
            branch = check("fork", fork)
            assert cold == check("original", tokens), ("modified prefix", n)
            q.prefix.clear()
            assert branch == check("fork,cold", fork), ("branch logits", n)
        seed, _ = front.prompt(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Print integers 1 through 200 with comma separators.",
                    }
                ],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        for base in [512, 4352]:
            prefix = seed[:3] + [17, 18, 19, 20] * (base // 4 - 1) + [21]
            for force in (False, True):
                q.prefix.clear()
                u = prefix + [33] + seed[3:]
                v = prefix + [34] + seed[3:]
                run(native, q, Request(u, 1, True), "seed")
                hot = run(native, q, Request(v, 135, True), "fork,decode", force)
                q.prefix.clear()
                cold = run(native, q, Request(v, 135, True), "cold,decode", force)
                assert hot == cold, ("branch draft/replay", base, force)
        # Sequential requests can discover a branch between the old checkpoints.
        common = [31, 41, 59, 26] * 160

        def branch(suffix, hit):
            r = Request(common + [suffix] * 263, 1, True, 1)
            out = run(native, q, r, "discovery")
            assert r.cached == hit
            return out

        q.prefix.clear()
        branch(21, 0)
        branch(22, 0)
        reuse = branch(23, 640)
        q.prefix.clear()
        branch(21, 0)
        assert branch(23, 0) == reuse
        q.prefix.clear()
        for i, color in enumerate([(23, 76, 190), (23, 76, 190), (23, 76, 189)]):
            ids, media = front.prompt(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": color_png(*color)},
                                },
                                {
                                    "type": "text",
                                    "text": "Describe its color in English. "
                                    + " detail" * 151,
                                },
                            ],
                        }
                    ]
                }
            )
            r = Request(ids, 1, True, 1, media)
            result = run(native, q, r, "media")
            if i == 0:
                ref = result
            if i == 1:
                assert r.cached and result == ref
            else:
                assert not r.cached
        q.prefix.clear()
        assert len(q.free) == q.pages
        print(json.dumps(dict(q.counters)))
        print("roundtrip-check OK", flush=True)
    finally:
        native.close()


if __name__ == "__main__":
    main()
