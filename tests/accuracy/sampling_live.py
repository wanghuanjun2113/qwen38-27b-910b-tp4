"""Device self-test. Compare committed tokens, not just detokenized text."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.engine.runtime import LIB_DIR, Runtime
from qweninfer.engine.scheduler import Queue, Request, Sampling, policy_snapshot

p = argparse.ArgumentParser()
p.add_argument("--perf", action="store_true")
p.add_argument("--eager", action="store_true")
p.add_argument("--paired", action="store_true")
p.add_argument("--widths", default="32,1,32")
p.add_argument("--batches", default="4")
p.add_argument("--ks", default="40,0")
p.add_argument("--count", type=int, default=96)
args = p.parse_args()
front = Frontend(Path(os.getenv("MODEL_DIR", "/model")))
rt = Runtime(
    SimpleNamespace(
        cache=Path(os.getenv("CACHE_DIR", "/cache")),
        model=Path(os.getenv("MODEL_DIR", "/model")),
        plan=LIB_DIR / "plan.so",
        pages=6849,
        width=32,
        eager=args.eager,
        prefix_checkpoints=16,
    )
)
prompts = [
    "Explain the underlying principles of mechanical engineering with examples.",
    "请详细介绍光合作用的原理和过程，至少五百字。",
    "Write Python with comments to implement the longest increasing subsequence.",
    "Write a story about a researcher visiting an island on a sailboat.",
]


def encode(text):
    return front.prompt(
        {
            "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )[0]


def run(width, cases, count, label):
    q = Queue(6849, width, prefix_slots=0)
    rows = [
        Request(ids, count, ignore_eos=True, sampling=params) for ids, params in cases
    ]
    q.pending.extend(rows)
    _, q.select = policy_snapshot(q.chunk, width)
    # Finish all prefills before timing decode steps.
    outputs = []
    start = None
    while step := q.schedule():
        if step.prefill:
            out, _ = rt.run(step)
            list(q.commit(step, out))
            q.decode_due = False
            continue
        if start is None:
            start = time.monotonic()
        out, _ = rt.run(step)
        list(q.commit(step, out))
        outputs.append(sum(map(len, out)))
    end = time.monotonic()
    assert all(len(r.out) == count for r in rows)
    seq = [r.out for r in rows]
    print(
        "RESULT",
        json.dumps(
            {
                "label": label,
                "width": width,
                "batch": len(rows),
                "count": count,
                "steps": len(outputs),
                "sec": round(end - start, 6),
                "tok_s": round((count - 1) * len(rows) / (end - start), 2),
                "accepted": q.counters["spec_decode_num_accepted_tokens"],
                "history": q.counters["history_matches"],
                "sha256": hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
            }
        ),
        flush=True,
    )
    return seq


rt.start()
try:
    if args.perf:
        for b in map(int, args.batches.split(",")):
            for k in map(int, args.ks.split(",")):
                cases = [
                    (
                        encode(prompts[i % 4]),
                        Sampling.parse(
                            {
                                "temperature": 0.8,
                                "top_p": 0.95,
                                "top_k": k,
                                "seed": 100 + i,
                            }
                        ),
                    )
                    for i in range(b)
                ]
                if not args.paired:
                    for w in map(int, args.widths.split(",")):
                        run(w, cases, args.count, f"k{k}")
                    continue
                sequence = [("serial", 1, False), ("full7", 7, True)]
                if 0 < k <= 64:
                    sequence.append(("full", 32, True))
                sequence.append(("default", 32, False))
                ref = None
                for phase, order in [
                    ("warm", sequence),
                    ("fwd", sequence),
                    ("rev", sequence[::-1]),
                ]:
                    for name, w, full in order:
                        if full:
                            os.environ["C12_FULL_SAMPLING"] = "1"
                        else:
                            os.environ.pop("C12_FULL_SAMPLING", None)
                        got = run(w, cases, args.count, f"k{k}-{phase}-{name}")
                        if ref is None:
                            ref = got
                        assert got == ref, (name, w, b, k)
    else:
        opts = [
            (0.8, 40, 0.95),
            (1.2, 0, 0.91),
            (0.6, 2, 1),
            (0.0, 0, 1),
            (0.9, 256, 0.95),
            (1.5, 0, 1),
        ]
        cases = [
            (
                encode(prompts[i % 4]),
                Sampling.parse(
                    {"temperature": t, "top_k": k, "top_p": p, "seed": 5 + i}
                ),
            )
            for i, (t, k, p) in enumerate(opts)
        ]

        def compare(cases, count):
            oracle = run(1, cases, count, "serial")
            for width in (32, 32):
                got = run(width, cases, count, "spec")
                for i, (ref, act) in enumerate(zip(oracle, got)):
                    if ref != act:
                        j = next(j for j, (x, y) in enumerate(zip(ref, act)) if x != y)
                        print("MISMATCH", i, j, ref[j], act[j], flush=True)
                assert oracle == got

        compare(cases, args.count)
        compare([cases[0], cases[2], cases[3]], args.count)
        compare([cases[0], cases[2]], args.count)
        compare([cases[1], cases[5]], args.count)
        compare(
            [
                (
                    encode(
                        "Repeat exactly the following sentence one hundred times without numbering. The world is round and the sky is blue."
                    ),
                    Sampling(0.45, 0.85, 32, 1234),
                )
            ],
            160,
        )
        compare([([333] * 4047 + encode(prompts[0]), Sampling(0.8, 0.9, 32, 4842))], 72)
        print("OK", flush=True)
finally:
    rt.close()
