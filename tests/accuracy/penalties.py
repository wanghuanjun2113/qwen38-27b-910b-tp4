"""Direct 910B TP4 test of full-vocabulary scores and speculative histories.

Run on an isolated device group with the serving process stopped. Eager, one
sequence, one target row for the raw-score reference. The API still restricts
logprobs to single-token requests. No prompt or output strings are logged.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qweninfer.engine.controls import Controls
from qweninfer.engine.runtime import LIB_DIR, Runtime
from qweninfer.engine.scheduler import (
    TOKEN_COUNT,
    Queue,
    Request,
    Sampling,
    policy_snapshot,
)
from qweninfer.models.qwen38.frontend import Frontend


def draw(seed, position):
    mask = (1 << 64) - 1
    z = (seed + (position + 1) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (((z ^ (z >> 31)) >> 12) + 0.5) / (1 << 52)


def reference(logits, emitted, presence, frequency, sampling):
    # Compute from committed IDs only, independently of the native count table.
    bf16 = np.ctypeslib.as_array(logits)[:TOKEN_COUNT]
    scores = (bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    counts = np.bincount(emitted, minlength=TOKEN_COUNT)
    scores -= counts * frequency
    scores -= (counts > 0) * presence
    if not sampling:
        return int(np.argmax(scores))
    ids = np.argsort(-scores, kind="stable")[: sampling.top_k]
    p = np.exp((scores[ids] - scores[ids[0]]) / sampling.temperature)
    cdf = np.cumsum(p)
    last = min(int(cdf.searchsorted(cdf[-1] * sampling.top_p)), len(cdf) - 1)
    point = draw(sampling.seed, len(emitted)) * cdf[last]
    return int(ids[cdf.searchsorted(point, side="right")])


def run(rt, width, cases, limit, inspect=False):
    q = Queue(6849, width)
    _, q.select = policy_snapshot(q.chunk, width)
    rows = []
    for prompt, p, f, sampling in cases:
        row = Request(
            prompt,
            limit,
            ignore_eos=True,
            sampling=sampling,
            control=Controls(p, f, None, False, None) if p or f else None,
        )
        if inspect:
            assert width == 1 and len(cases) == 1 and rt.args.eager
            # Read the single actual LM-head row before sampling in every step.
            row.logprobs = 1
        q.pending.append(row)
        rows.append(row)
    while step := q.schedule():
        values, logits = rt.run(step)
        if inspect:
            row = rows[0]
            expected = reference(logits, row.out, p, f, sampling)
            if values != [[expected]]:
                raise AssertionError(f"score mismatch at position {len(row.out)}")
        for _, _, reason in q.commit(step, values):
            assert reason in (None, "length")
    assert len(q.free) == q.pages and not q.controlled
    assert all(len(r.out) == limit for r in rows)
    return [r.out for r in rows], q.counters["spec_decode_num_accepted_tokens"]


def main():
    settings = SimpleNamespace(
        cache=Path(os.getenv("CACHE_DIR", "/cache")),
        model=Path(os.getenv("MODEL_DIR", "/model")),
        plan=LIB_DIR / "plan.so",
        pages=6849,
        width=32,
        eager=True,
        prefix_checkpoints=0,
    )
    front = Frontend(settings.model)
    cases = []
    for i, (p, f, t, k) in enumerate(
        [
            (0, 0, 0, 0),
            (2, 0, 0, 0),
            (-2, 0, 0, 0),
            (0, 1.5, 0, 0),
            (0, -2, 0, 0),
            (0.01, 0.04, 0.7, 40),
            (-0.7, 0.18, 1.1, 0),
            (1.1, -0.25, 0.8, 65),
            (-0.7, 1.2, 1.3, 5),
            (0, 0, 0.75, 40),
        ]
    ):
        text = [
            "Write apple 50 times separated by spaces.",
            "请从1开始列出自然数，数字之间用逗号分隔。",
            "Write a paragraph about the history of astronomy.",
        ][i % 3]
        prompt = front.prompt(
            dict(
                messages=[dict(role="user", content=text)],
                chat_template_kwargs={"enable_thinking": False},
            )
        )[0]
        params = Sampling.parse(dict(temperature=t, top_p=0.91, top_k=k, seed=-171 + i))
        cases.append((prompt, p, f, params))
    rt = Runtime(settings)
    limit = 48
    try:
        rt.start()
        expected = [run(rt, 1, [case], limit, True)[0][0] for case in cases]
        for width in (1, 32):
            for reverse in (False, True):
                order = cases[::-1] if reverse else cases
                actual, accepted = run(rt, width, order, limit)
                if reverse:
                    actual.reverse()
                assert actual == expected and bool(accepted) == (width > 1)
                print(
                    json.dumps(
                        dict(
                            width=width,
                            reverse=reverse,
                            rows=len(actual),
                            same=len(actual) * limit,
                            accepted=accepted,
                        )
                    ),
                    flush=True,
                )
    finally:
        rt.close()


if __name__ == "__main__":
    main()
