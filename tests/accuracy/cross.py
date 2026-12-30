"""Compare scalar, homogeneous and mixed decode orders on simple public inputs."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.engine.runtime import LIB_DIR, Runtime
from qweninfer.engine.scheduler import PAGE, Queue, Request, Step


def complete(native, prompts, width, limit, mix):
    q = Queue(4096, width)
    requests = [Request(p, limit, True) for p in prompts]
    q.pending.extend(requests)

    def choose(n, accepted, due, chunk, capacity):
        if n:
            return "prefill", min(chunk, n)
        return "decode", capacity

    q.select = choose
    epoch = 0
    while step := q.schedule():
        if mix and not step.prefill:
            rows = list(step.rows)
            random.Random(epoch).shuffle(rows)
            num = len(rows)
            if num > 1:
                split = 1 + (epoch % (num - 1))
                # Force a wrong suffix in alternate slots, confirm rejection and rollback.
                suffix = tuple(() if i < split else (0,) * 31 for i in range(num))
                step = Step(tuple(rows), False, 32, True, 5, suffix, split)
            epoch += 1
        assert all(
            r.done + n <= len(r.pages) * PAGE
            for r, n in zip(step.rows, step.lengths(), strict=True)
        )
        predicted, _ = native.run(step)
        if step.regular:
            for items in predicted[step.regular :]:
                assert items[:-1] == [0] * (len(items) - 1)
        for _, _, finish in q.commit(step, predicted):
            if finish == "error":
                raise RuntimeError("invalid token")
    assert len(q.free) == q.pages and all(len(r.out) == limit for r in requests)
    return [r.out for r in requests]


def compare(tag, a, b):
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        first = next((j for j in range(len(x)) if x[j] != y[j]), len(x))
        print(
            json.dumps(
                dict(
                    check=tag,
                    row=i,
                    same_prefix=first,
                    extent=len(x),
                    differences=sum(c != d for c, d in zip(x, y, strict=True)),
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="plan")
    parser.add_argument("--cache", type=Path, default=Path(os.getenv("CACHE_DIR", "/cache")))
    parser.add_argument("--limit", type=int, default=52)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--extend", type=int, default=0)
    opts = parser.parse_args()
    args = SimpleNamespace(
        model=Path(os.getenv("MODEL_DIR", "/model")),
        cache=opts.cache,
        plan=LIB_DIR / (opts.plan + ".so"),
        width=32,
        pages=4096,
        eager=opts.eager,
    )
    f = Frontend(args.model)
    prompts = []
    for length, start in [(126, 1), (239, 51), (379, 200), (511, 600)]:
        length += opts.extend
        question = f"List exactly 100 consecutive integers starting at {start}, separated by a comma and a space. No explanation."
        ids, _ = f.prompt(
            dict(
                messages=[{"role": "user", "content": question}],
                chat_template_kwargs=dict(enable_thinking=False),
            )
        )
        blank = f.tokens.encode(" x", add_special_tokens=False).ids[0]
        seq = ids[:3] + [blank] * (length - len(ids)) + ids[3:]
        assert len(seq) == length
        prompts.append(seq)
    rt = Runtime(args)
    rt.start()
    try:
        truth = complete(rt, prompts, 1, opts.limit, False)
        for tag, width, mix in [
            ("fixed", 5, False),
            ("mixed", 32, True),
            ("repeat", 32, True),
        ]:
            actual = complete(rt, prompts, width, opts.limit, mix)
            compare(tag, truth, actual)
            assert truth == actual, tag
            if tag == "mixed":
                previous = actual
            if tag == "repeat":
                compare("stability", previous, actual)
                assert previous == actual
        for ids in truth:
            print(json.dumps(dict(sample=f.tokens.decode(ids[:18]))), flush=True)
    finally:
        rt.close()


if __name__ == "__main__":
    main()
