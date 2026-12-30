"""Synthetic scheduler tests. Use only the public engine implementation, no GPU."""

import json, random, sys, traceback
from collections import Counter
from qweninfer.engine.scheduler import Queue, Request, PAGE, WIDTH, CONTEXT, policy_snapshot
from qweninfer.engine.runtime import prepare


def invariant(q):
    live = Counter()
    refs = Counter()
    pins = Counter()
    for slot, r in q.active.items():
        assert slot == r.slot and len(set(r.pages)) == len(r.pages)
        assert 0 <= r.uploaded <= len(r.pages) <= r.capacity
        live.update(r.pages)
        if r.restore:
            assert q.prefix.entries[r.restore.frame] is r.restore
            pins[r.restore.frame] += 1
            assert r.restore.scope == r.scope and r.key.startswith(r.restore.key)
        assert r.cached % PAGE == 0 and 0 <= r.cached < len(r.prompt)
    assert len(q.active) + len(q.slots) == 32 and not (q.active.keys() & set(q.slots))
    assert len(set(q.slots)) == len(q.slots)
    assert dict(live) == dict(q.prefix.live)
    assert len(q.prefix.entries) <= q.prefix.capacity
    refs.update(live)
    for i, e in q.prefix.entries.items():
        assert e.frame == i and e.pins == pins[i]
        assert len(e.key) == 4 * PAGE * len(e.pages)
        assert len(set(e.pages)) == len(e.pages)
        refs.update(e.pages)
    assert len(q.free) + len(refs) == q.pages
    assert not (refs.keys() & set(q.free))
    assert len(q.free) == len(set(q.free))
    assert refs + Counter(q.free) and all(0 <= i < q.pages for i in list(refs) + q.free)
    assert [refs[i] for i in range(q.pages)] == q.prefix.refs


def run(scenario, q, requests, seed, mode=None, stagger=False):
    rng = random.Random(seed)
    _, q.select = policy_snapshot(q.chunk, q.width)
    todo = list(requests)
    if not stagger:
        q.pending.extend(todo)
        todo = []
    mapped = {}
    stats = Counter()
    steps = 0
    peak = active = pending = 0
    if mode == "wait":
        q.pending.extend(Request([123] * 8, 1) for _ in range(2))
    while steps < 60000:
        if todo and (not q.active and not q.pending or rng.random() < 0.21):
            for _ in range(min(len(todo), rng.randrange(1, 13))):
                q.pending.append(todo.pop(0))
        pending = max(pending, len(q.pending))
        step = q.schedule()
        invariant(q)
        if step is None:
            assert not q.active and not q.pending, (
                "stalled",
                len(q.active),
                len(q.pending),
                len(q.free),
            )
            if todo:
                continue
            break
        steps += 1
        peak = max(peak, len(q.prefix.live))
        active = max(active, len(q.active))
        inp, table = prepare(step)
        if steps == 1 and mode == "wait":
            stats["admitted_first"] = len(q.active)
            stats["waiting_first"] = len(q.pending)
        if steps == 1 and mode == "cancel_owner":
            max(q.active.values(), key=q.promise).cancelled = True
        if mode == "random_cancel" and rng.random() < 0.012:
            r = rng.choice(list(q.active.values()) + list(q.pending))
            if not r.cancelled:
                stats["cancelled"] += 1
            r.cancelled = True
        outs = []
        for i, (r, n) in enumerate(zip(step.rows, step.lengths(), strict=True)):
            assert r.done + n <= len(r.pages) * PAGE, (
                "write_overflow",
                r.done,
                n,
                len(r.pages),
            )
            if table is not None:
                mapped[r.slot] = list(table[: len(r.pages)])
            if inp.lengths[i]:
                assert len(mapped[r.slot]) + 1 == inp.lengths[i]
                mapped[r.slot].append(inp.next[i])
            assert mapped[r.slot] == r.pages
            if r.restore:
                stats["bound"] += 1
                assert r.scope == r.restore.scope
                assert r.prompt[: r.done] == list(memoryview(r.restore.key).cast("I"))
                if r.fork:
                    idx = r.done // PAGE - 1
                    assert r.pages[idx] != r.restore.pages[-1]
                    assert inp.fork_page - 1 == r.restore.pages[-1]
                    assert inp.fork_loc // PAGE == r.pages[idx]
                else:
                    assert tuple(r.pages[: r.done // PAGE]) == r.restore.pages
            # Every physical page written by this step must be private.
            for pos in range(r.done // PAGE, (r.done + n - 1) // PAGE + 1):
                assert q.prefix.refs[r.pages[pos]] == 1, (
                    "shared_write",
                    r.slot,
                    pos,
                    n,
                )
            if step.prefill:
                outs.append([] if r.done + n < len(r.prompt) else [17])
            else:
                outs.append(
                    [17] * (n if mode != "random_cancel" else rng.randint(1, n))
                )
        for r, ids, finish in q.commit(step, outs):
            assert finish != "error"
            if finish:
                stats["completed"] += 1
        invariant(q)
    assert steps < 60000
    assert all(r.cancelled or len(r.out) == r.limit for r in requests)
    assert not q.pending and not q.active
    q.prefix.clear()
    invariant(q)
    assert len(q.free) == q.pages
    return dict(
        scenario=scenario,
        steps=steps,
        peak=peak,
        active=active,
        pending=pending,
        free=len(q.free),
        stats=dict(stats),
        counters=dict(q.counters),
    )


def traffic(seed, width):
    rng = random.Random(seed)
    sizes = [
        1,
        126,
        127,
        128,
        129,
        255,
        256,
        257,
        512,
        819,
        820,
        1023,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        8191,
        16384,
        18431,
        18432,
        18433,
        21600,
        40959,
    ]
    rr = []
    for i in range(68):
        n = rng.choice(sizes)
        code = rng.randint(31, 35)
        ids = [code] * n
        ids[max(0, n - rng.randint(1, 220))] = 100 + i
        cap = rng.choice(
            [1, 2, 32, 97, 128, 255, 384, 777] + ([1450, 3050] if width > 1 else [])
        )
        rr.append(
            Request(ids, cap, True, cache_salt=rng.choice([None, None, "A", "B"]))
        )
    return rr


def tests():
    for frames in (0, 1, 2, 16):
        for width in (7, 32):
            for seed in (17, 41, 903):
                q = Queue(
                    1025,
                    width,
                    chunk=1024 if seed == 41 else 18432,
                    prefix_slots=frames,
                )
                yield (
                    f"churn-{frames}-{width}-{seed}",
                    q,
                    traffic(seed, width),
                    seed,
                    "random_cancel",
                    True,
                )
    for seed in (2026, 413):
        yield (
            f"single-{seed}",
            Queue(1025, 1, prefix_slots=2),
            traffic(seed, 1),
            seed,
            "random_cancel",
            True,
        )
    for pages in [1025, 6849]:
        for kind in ["cancel_owner", "wait"]:
            rr = [
                Request([i + 23] * 131040, 32, True)
                for i in range(1 if pages == 1025 else 6)
            ]
            if pages == 6849:
                rr.append(Request([42] * 89409, 12, True))
            yield (
                f"{pages}-{kind}",
                Queue(pages, 32, prefix_slots=16),
                rr,
                99,
                kind,
                False,
            )
    for salt in (False, True):
        rr = [
            Request(
                [89] * 4096 + [j + 100], 510, True, cache_salt=str(j) if salt else None
            )
            for j in range(72)
        ]
        yield (
            f"fanout-{salt}",
            Queue(1025, 32, prefix_slots=2),
            rr,
            71,
            "random_cancel",
            False,
        )
    for frames in (0, 1, 16):
        rr = [Request([82] * 32, CONTEXT - 32, True)] + [
            Request([j + 100] * 8191, 1) for j in range(3)
        ]
        yield (
            f"reserve-cancel-{frames}",
            Queue(1025, 32, prefix_slots=frames),
            rr,
            173,
            "cancel_owner",
            False,
        )
    # A long head-of-line request should block admission but eventually drain.
    rr = [
        Request([1] * 80000, 256, True),
        Request([2] * 80000, 16, True),
        Request([3] * 8, 4, True),
    ]
    yield "fifo", Queue(1025, 32, prefix_slots=1), rr, 18, "wait", False


if __name__ == "__main__":
    failures = 0
    for item in tests():
        try:
            print(json.dumps({"ok": True, **run(*item)}), flush=True)
        except Exception:
            failures += 1
            print(
                json.dumps(
                    {
                        "ok": False,
                        "scenario": item[0],
                        "exception": traceback.format_exc(),
                    }
                ),
                flush=True,
            )
    sys.exit(bool(failures))
