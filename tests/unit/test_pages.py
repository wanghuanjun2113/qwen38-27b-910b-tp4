import random
import unittest

from qweninfer.engine.runtime import prepare
from qweninfer.engine.scheduler import CONTEXT, PAGE, WIDTH, Queue, Request


class Pages(unittest.TestCase):
    def test_long_budget_is_not_resident(self):
        q = Queue(4096, 16)
        q.pending.extend(Request([18] * (512 + i), 65536) for i in range(32))
        q.schedule()
        self.assertEqual(len(q.active), 32)
        self.assertLess(q.pages - len(q.free), 300)

    def test_more_than_pool_and_reorder(self):
        rng = random.Random(33)
        q = Queue(1025, 16)
        requests = []
        for i in range(53):
            size = rng.randrange(2000, 12000)
            n = rng.randrange(160, 7200)
            r = Request([i] * size, n, True)
            requests.append(r)
            q.pending.append(r)
        gpu = {}
        for _ in range(12000):
            step = q.schedule()
            if step is None:
                break
            inp, table = prepare(step)
            for i, r in enumerate(step.rows):
                if table is not None:
                    gpu[r.slot] = list(table[: len(r.pages)])
                if inp.lengths[i]:
                    self.assertEqual(len(gpu[r.slot]) + 1, inp.lengths[i])
                    gpu[r.slot].append(inp.next[i])
                self.assertEqual(r.pages, gpu[r.slot])
                self.assertLessEqual(r.done + step.width, PAGE * len(r.pages))
            if rng.random() < 0.004:
                rng.choice(step.rows).cancelled = True
            list(
                q.commit(
                    step, [[42] * (1 if step.prefill else rng.randint(1, step.width)) for _ in step.rows]
                )
            )
            used = [p for r in q.active.values() for p in r.pages]
            self.assertEqual(len(used) + len(q.free), q.pages)
            self.assertEqual(len(set(used + q.free)), q.pages)
        self.assertTrue(q.counters["capacity_stalls"] > 0)
        self.assertTrue(q.counters["page_extensions"] > 0)
        self.assertTrue(all(r.cancelled or len(r.out) == r.limit for r in requests))
        self.assertEqual(len(q.free), q.pages)

    def test_oversubscription_and_owner_exit(self):
        q = Queue(1031, 16)
        r = Request([1] * 64, CONTEXT - 64, True)
        q.pending.extend([r, Request([1] * 127, CONTEXT - 127, True), Request([3] * 128, 256, True)])
        first = q.schedule()
        self.assertEqual(len(q.active), 3)
        r.cancelled = True
        list(q.commit(first, [[1]]))
        step = q.schedule()
        self.assertTrue(step.prefill)
        self.assertEqual(len(q.active), 2)
        owner = next(iter(q.active.values()))
        self.assertGreaterEqual(len(q.free), owner.capacity - len(owner.pages))

    def test_last_verification_can_extend_past_end(self):
        q = Queue(1025, WIDTH)
        r = Request([1] * 127, 3, True)
        q.pending.append(r)
        list(q.commit(q.schedule(), [[1]]))
        s = q.schedule()
        self.assertEqual(s.width, WIDTH)
        list(q.commit(s, [[7] * s.width]))
        self.assertEqual(q.counters["verified_positions"], WIDTH)
        self.assertEqual(q.counters["issued_positions"], 2)
        self.assertEqual(q.counters["issued_draft_tokens"], 2)
        self.assertEqual(q.counters["generation_tokens"], 3)
