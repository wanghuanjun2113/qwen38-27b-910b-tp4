"""Lifetime, fork and coverage tests with a deterministic scheduler-only backend."""

import random
import unittest
from collections import Counter

from qweninfer.engine.runtime import prepare
from qweninfer.engine.scheduler import CONTEXT, PAGE, Queue, Request
from qweninfer.models.qwen38.vision import ImageInput, Media


class Prefix(unittest.TestCase):
    def check(self, q):
        live = Counter(p for r in q.active.values() for p in r.pages)
        owners = live.copy()
        frames = Counter(r.restore.frame for r in q.active.values() if r.restore)
        for i, e in q.prefix.entries.items():
            self.assertEqual((i, frames[i]), (e.frame, e.pins))
            self.assertEqual(len(e.pages) * 4 * PAGE, len(e.key))
            self.assertEqual(len(set(e.pages)), len(e.pages))
            owners.update(e.pages)
        self.assertEqual(live, q.prefix.live)
        self.assertEqual(len(set(q.free)), len(q.free))
        self.assertEqual(set(q.free), set(range(q.pages)) - set(owners))
        self.assertEqual(q.prefix.refs, [owners[i] for i in range(q.pages)])

    def apply(self, q, step):
        results = []
        for r, n in zip(step.rows, step.lengths(), strict=True):
            if step.prefill and r.done + n < len(r.prompt):
                results.append([])
            else:
                results.append([42] * (1 if step.prefill else n))
        list(q.commit(step, results))

    def flush(self, q):
        while step := q.schedule():
            self.apply(q, step)
        self.check(q)
        self.assertFalse(q.pending or q.active)

    def test_pages_and_lookahead(self):
        q = Queue(1025, 8, prefix_slots=2)
        prompt = [11] * 384 + [18, 12]
        origin = Request(prompt, 32)
        q.pending.append(origin)
        a = q.schedule()
        self.assertEqual((a.width, a.preserve, a.cut), (386, 1, 384))
        self.apply(q, a)
        self.flush(q)
        original = q.prefix.entries[1].pages
        same = Request(prompt, 32)
        fork = Request(prompt[:-2] + [1], 32)
        q.pending.extend([same, fork])
        a = q.schedule()
        meta, pages = prepare(a)
        self.assertEqual(
            (a.width, meta.restore, meta.fork_page, meta.start[0]), (2, 1, 0, 384)
        )
        self.assertEqual(tuple(pages[:3]), original)
        self.assertEqual(fork.pages[:2], same.pages[:2])
        self.assertNotEqual(fork.pages[2], same.pages[2])
        self.check(q)
        self.apply(q, a)
        self.apply(q, q.schedule())
        b = q.schedule()
        self.assertTrue(b.prefill)
        meta, pages = prepare(b)
        self.assertEqual(meta.fork_page, original[-1] + 1)
        self.assertEqual(meta.fork_loc, pages[2] * PAGE + 127)
        self.assertEqual((meta.restore, meta.ids[0]), (1, 1))
        self.apply(q, b)
        self.flush(q)
        self.assertEqual(q.counters["prefix_cache_hits"], 2 * 384)
        self.assertEqual(q.counters["prefix_forks"], 1)
        self.assertEqual(q.counters["prompt_tokens"], 2 * 386 + 385)
        self.assertEqual(q.counters["prefill_tokens"], 386 + 2 + 1)
        q.prefix.clear()
        self.check(q)

    def test_later_branch_and_upgrade(self):
        q = Queue(1025, 8, prefix_slots=10)
        common = [71] * 699
        for i, expected in enumerate([0, 0, 640]):
            r = Request(common + [i] * 640, 1)
            q.pending.append(r)
            self.flush(q)
            self.assertEqual(r.cached, expected)
        # Both initially match the old 640 entry. The first pair exposes a
        # longer branch, so the second request can bind the newer checkpoint.
        left, right = [Request(common + [40] * 351 + [i] * 289, 1) for i in (81, 82)]
        q.pending.extend([left, right])
        self.flush(q)
        self.assertEqual((left.cached, right.cached), (640, 1024))
        q.prefix.clear()
        self.check(q)

    def test_waiting_fanout(self):
        q = Queue(1025, 8, prefix_slots=8)
        requests = [Request([9] * 1300 + [i] * 400, 9) for i in range(5)]
        q.pending.extend(requests)
        self.flush(q)
        self.assertEqual([r.cached for r in requests], [0] + [1280] * 4)
        self.assertEqual(q.counters["prefix_forks"], 0)

    def test_cancel_and_pinned(self):
        q = Queue(1025, 8, prefix_slots=1)
        r = Request([1] * 513, 12)
        q.pending.append(r)
        step = q.schedule()
        r.cancelled = True
        self.apply(q, step)
        self.assertFalse(q.prefix.entries)
        q.pending.append(Request(r.prompt, 1))
        self.flush(q)
        q.pending.extend([Request([2] * 1025, 1), Request(r.prompt, 4)])
        s = q.schedule()
        self.assertFalse(s.preserve)
        self.assertEqual(q.prefix.entries[1].pins, 1)
        with self.assertRaises(RuntimeError):
            q.prefix.clear()
        q.active[1].cancelled = True
        self.apply(q, s)
        self.flush(q)
        self.assertEqual(q.prefix.entries[1].pins, 0)

    def test_matching_reduction_layout(self):
        # A different logical reduction can change the cached BF16 result.
        for first, other, expected in [
            (130, 148, 0),
            (270, 275, 256),
            (819, 820, 0),
            (900, 901, 0),
            (900, 900, 896),
            (1024, 1030, 0),
            (2047, 2048, 0),
            (2049, 2701, 2048),
        ]:
            q = Queue(1025, 8, prefix_slots=3)
            a, b = (Request([81] * n, 2) for n in [first, other])
            q.pending.append(a)
            self.flush(q)
            q.pending.append(b)
            self.flush(q)
            self.assertEqual(b.cached, expected, (first, other))
            q.prefix.clear()
            self.check(q)

    def test_alignment_and_scopes(self):
        for width in [1, 8]:
            for length in [1, 127, 128, 129, 256, 257, 8193, CONTEXT - 2]:
                q = Queue(1025, width, prefix_slots=2)
                for salt in ["x", "x", None]:
                    r = Request([1] * length, 1, cache_salt=salt)
                    q.pending.append(r)
                    prev = q.counters["prefix_cache_queries"]
                    self.flush(q)
                    self.assertEqual(
                        r.cached,
                        ((length - 1) // PAGE) * PAGE if prev == length else 0,
                    )
                self.assertLessEqual(len(q.prefix.entries), 2)
                q.prefix.clear()
                self.assertEqual(len(q.free), q.pages)
        for salt in [False, 1, [], "", "a" * 257]:
            with self.assertRaises(ValueError):
                Request([9], 1, cache_salt=salt)

    def test_image_keys(self):
        q = Queue(1025, 8, prefix_slots=4)
        for i, (data, offset, hit) in enumerate(
            [(b"a", 8, 0), (b"b", 8, 0), (b"a", 9, 0), (b"a", 8, 256)]
        ):
            item = ImageInput(data, 16, 16, offset)
            r = Request([1] * 265, 5, media=Media([item], None, 0))
            q.pending.append(r)
            self.flush(q)
            self.assertEqual(r.cached, hit, i)
            item.blob = b""

    def test_churn_and_eviction(self):
        rng = random.Random(92)
        q = Queue(1031, 32, 4096, prefix_slots=5)
        originals = []
        for i in range(85):
            prefix = rng.choice((1024, 4096, 8192, 32768))
            length = rng.randint(1, 1536)
            r = Request(
                [rng.randrange(3)] * prefix + [i] * length,
                rng.randrange(64, 4000),
                True,
            )
            originals.append(r)
            q.pending.append(r)
        for j in range(15000):
            s = q.schedule()
            if not s:
                break
            if rng.random() < 0.018:
                rng.choice(list(q.active.values())).cancelled = True
            self.apply(q, s)
            if s.prefill or j % 37 == 0:
                self.check(q)
        self.assertTrue(q.counters["prefix_evictions"] > 10)
        self.assertTrue(q.counters["prefix_cache_hits"] > 0)
        self.assertFalse(q.active or q.pending)
        self.assertTrue(all(r.cancelled or len(r.out) == r.limit for r in originals))
        q.prefix.clear()
        self.check(q)


if __name__ == "__main__":
    unittest.main()
