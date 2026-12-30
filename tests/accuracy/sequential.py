"""Compare speculative acceptance, forced rejection and page crossings to actual serial decoding."""

import argparse
import hashlib
import os
from array import array
from pathlib import Path
from types import SimpleNamespace

from qweninfer.models.qwen38.frontend import Frontend
from qweninfer.engine.runtime import LIB_DIR, Runtime
from qweninfer.engine.scheduler import Queue, Request, Step, policy_snapshot


def run(engine, ids, width, count, reference=None, corrupt=False):
    queue = Queue(4096, width, prefix_slots=3)
    _, queue.select = policy_snapshot(18432, width)
    r = Request(ids, count, ignore_eos=True)
    queue.pending.append(r)
    commits = []
    while step := queue.schedule():
        left = count - len(r.out)
        if reference and not step.prefill:
            # Supply known outputs only in this offline numerical equivalence test.
            sequence = reference[len(r.out) : len(r.out) + width - 1]
            expect = width
            if corrupt:
                expect = (1, 4, 17, 2, 28, 6)[len(commits) % 6]
                if expect <= len(sequence):
                    sequence[expect - 1] = (sequence[expect - 1] + 1) % 247000
            sequence.extend([0] * (width - 1 - len(sequence)))
            step = Step((r,), False, width, True, 2, (tuple(sequence),))
        outputs, _ = engine.run(step)
        if not step.prefill:
            valid = len(outputs[0])
            assert r.done >= 4096 or r.done + valid <= 4096
            if reference:
                budget = min(left, expect)
                if r.done < 4096:
                    budget = min(budget, 4096 - r.done)
                assert min(left, valid) == budget, (r.done, valid, budget, commits)
            commits.append(valid)
        list(queue.commit(step, outputs))
    assert not queue.active and len(r.out) == count
    assert sum(commits) == queue.counters["replayed_positions"]
    queue.prefix.clear()
    assert len(queue.free) == queue.pages
    return r.out, commits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path(os.getenv("CACHE_DIR", "/cache")))
    p.add_argument("--lengths", default="223,1536,4068,4095,8191,16436")
    p.add_argument("--tokens", type=int, default=147)
    opts = p.parse_args()
    args = SimpleNamespace(
        cache=opts.cache,
        model=Path(os.getenv("MODEL_DIR", "/model")),
        plan=LIB_DIR / "plan.so",
        width=32,
        pages=4096,
        prefix_checkpoints=3,
        eager=False,
    )
    runtime = Runtime(args)
    f = Frontend(args.model)
    raw = f.tokens.encode(
        "编号、材料、批号和检验结果均在表格中逐行记录。\n", add_special_tokens=False
    ).ids
    end, _ = f.prompt(
        dict(
            messages=[
                dict(
                    role="user",
                    content="Explain why polar days are longer in summer. Then show an example in Python that estimates daylight.",
                )
            ]
        )
    )
    runtime.start()
    try:
        for length in map(int, opts.lengths.split(",")):
            assert length > len(end)
            ids = (raw * (1 + length // len(raw)))[: length - len(end)] + end
            gold, base = run(runtime, ids, 1, opts.tokens)
            checks = []
            for hard, reject in ((False, False), (True, False), (True, True)):
                out, steps = run(
                    runtime, ids, 32, opts.tokens, gold if hard else None, reject
                )
                assert out == gold, (
                    length,
                    hard,
                    reject,
                    next(i for i, (a, b) in enumerate(zip(out, gold)) if a != b),
                )
                checks.append(len(steps))
            print(
                "serial",
                length,
                len(gold),
                len(base),
                *checks,
                hashlib.sha256(array("I", gold)).hexdigest()[:16],
                flush=True,
            )
        print("sequential-check OK")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
