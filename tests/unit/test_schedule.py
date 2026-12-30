import random
import unittest

from qweninfer.engine.runtime import prepare
from qweninfer.engine.scheduler import CHUNK, CONTEXT, Queue, Request


class TestQueue(unittest.TestCase):
    def test_capacity_and_release(self):
        q = Queue(4100, 4)
        for i in range(33):
            q.pending.append(Request([10, 20, 30], 8))
        step = q.schedule()
        self.assertEqual((len(q.active), len(q.pending)), (32, 1))
        req = step.rows[0]
        req.cancelled = True
        self.assertEqual(list(q.commit(step, [[17]])), [])
        self.assertNotIn(req, q.schedule().rows)
        self.assertEqual(len(q.active), 32)
        for r in q.active.values():
            r.cancelled = True
        self.assertIsNone(q.schedule())
        self.assertEqual(len(q.free), 4100)
        self.assertEqual(len(set(q.free)), 4100)

    def test_128k_and_overhang(self):
        q = Queue(1025, 16)
        r = Request([37] * (CONTEXT - 3), 3)
        q.pending.extend((r, Request([42], 1)))
        blocks = 8
        for i in range(blocks):
            step = q.schedule()
            self.assertEqual(len(q.pending), 1)
            self.assertEqual(step.width, 16384 if i < 7 else 16381)
            packed, pages = prepare(step)
            self.assertEqual(pages is None, i != 0)
            self.assertEqual(packed.next[0], 37 if i < blocks - 1 else -1)
            self.assertEqual(len(r.pages), 1025)
            list(q.commit(step, [[8]] if i == blocks - 1 else [[]]))
        step = q.schedule()
        self.assertFalse(step.prefill)
        self.assertLessEqual(r.done + step.width, len(r.pages) * 128)
        res = list(q.commit(step, [list(range(16))]))
        self.assertEqual(res[0][1:], ([0, 1], "length"))
        self.assertEqual(len(q.free), 1025)
        self.assertTrue(q.schedule().prefill)

    def test_short_tail(self):
        for length, width in ((16385, 16385), (CHUNK, CHUNK), (CHUNK + 1, 16384)):
            q = Queue(2048, 16)
            q.pending.append(Request([1] * length, 64))
            self.assertEqual(q.schedule().width, width)

    def test_stop_and_replay(self):
        q = Queue(1100, 4)
        r = Request([8], 20)
        q.pending.append(r)
        for accepted, ids in [
            (1, [18]),
            (1, [19, 20, 21]),
            (3, [22, 23]),
            (2, [24, 248046, 25]),
        ]:
            step = q.schedule()
            inp, _ = prepare(step)
            self.assertEqual(r.accepted, accepted)
            self.assertEqual(inp.past[0], 0)
            list(q.commit(step, [ids]))
        self.assertEqual(r.out, [18, 19, 20, 21, 22, 23, 24, 248046])
        self.assertEqual(q.accepted_per_position, [3, 2, 0])
        self.assertEqual(q.offered_per_position, [3, 3, 3])
        self.assertEqual(q.counters["spec_decode_num_accepted_tokens"], 5)
        self.assertIn('position="0"} 3', q.metrics())
        self.assertEqual(len(q.active), 0)

    def test_random_churn(self):
        rng = random.Random(1)
        q = Queue(1600, 8)
        for _ in range(150):
            q.pending.append(Request([7] * rng.randint(1, 28000), rng.randint(1, 70), True))
        while s := q.schedule():
            if rng.random() < 0.02:
                rng.choice(s.rows).cancelled = True
            output = [[9] * (1 if s.prefill else rng.randint(1, s.width)) for r in s.rows]
            list(q.commit(s, output))
            for r in q.active.values():
                if r.out:
                    self.assertEqual(r.done, len(r.prompt) + len(r.out) - 1)
            pages = q.free + [p for r in q.active.values() for p in r.pages]
            self.assertEqual(len(pages), len(set(pages)))
            self.assertEqual(len(pages), q.pages)
        self.assertEqual(len(q.free), q.pages)

    def test_input(self):
        for prompt, n in (([], 1), ([1], 0), ([1], CONTEXT), ([True], 5), ([-1], 1), ([248077], 1)):
            with self.assertRaises(ValueError):
                Request(prompt, n)


class TestPolicy(unittest.TestCase):
    def test_bounded_decision(self):
        from qweninfer.engine.scheduler import decision

        for result in [("decode", 1), ("decode", 4.0), ("prefill", -1), ("prefill", 33), ("decode", 12)]:
            with self.assertRaises(ValueError):
                decision(lambda *a: result, 32, (3,), False, 128, 4)
        self.assertEqual(decision(lambda *a: ("decode", 3), 32, (3,), False, 128, 4), ("decode", 3))

    def test_snapshot_survives_change(self):
        import tempfile
        from pathlib import Path

        from qweninfer.engine.scheduler import policy_snapshot

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.py"
            path.write_text("def select(r, a, d, c, w): return ('prefill',min(c,r)) if r else ('decode',2)")
            _, fn = policy_snapshot(1024, 4, path)
            path.write_text("def select(*args): return ('decode',44)")
            with self.assertRaises(ValueError):
                policy_snapshot(1024, 4, path)
            self.assertEqual(fn(0, (1,), True, 1024, 4), ("decode", 2))
