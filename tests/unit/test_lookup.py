import unittest

from qweninfer.engine.runtime import SLOTS, prepare
from qweninfer.engine.scheduler import TOKEN_COUNT, Queue, Request


class Lookup(unittest.TestCase):
    def test_prompt_and_overlap(self):
        a = Request([1, 2, 3, 4, 5, 6, 7, 8, 3, 4], 16)
        a.out = [5]
        self.assertEqual(a.continuation(3, 3), (6, 7, 8))
        a.out.extend([6, 7, 8, 1, 2, 3])
        self.assertEqual(a.continuation(2, 3), (4, 5))
        b = Request([4, 8] * 10, 16)
        b.out = [4, 8]
        self.assertEqual(b.continuation(5, 8), (4, 8, 4, 8, 4))
        c = Request([2] * 8, 16)
        self.assertEqual(c.continuation(4, 8), ())
        c.out = [5]
        self.assertEqual(c.continuation(4, 8), ())

    def test_mixed_and_commit(self):
        q = Queue(2048, 16)
        a = Request([1, 2] * 6, 48)
        b = Request([42, 13, 31], 48)
        q.pending.extend([a, b])
        s = q.schedule()
        list(q.commit(s, [[1]]))
        s = q.schedule()
        list(q.commit(s, [[2]]))
        s = q.schedule()
        list(q.commit(s, [[47]]))

        def select(*args):
            return "decode", 4

        select.lookup = (8, 8, 16)
        q.select = select
        s = q.schedule()
        self.assertEqual((s.width, s.source), (8, 4))
        inp, _ = prepare(s)
        self.assertEqual(inp.ids[SLOTS : SLOTS + 8], [2, 1, 2, 1, 2, 1, 2, 1])
        self.assertEqual(inp.ids[SLOTS + 8], -1)
        # The only outputs that commit come back from the target, even after a wrong guess.
        list(q.commit(s, [[97], [98]]))
        self.assertEqual(a.out, [1, 2, 97])
        self.assertEqual(b.out, [47, 98])
        self.assertFalse(q.schedule().proposals[0])

    def test_two_width_groups(self):
        q = Queue(2048, 16)
        a = Request([1, 2] * 6, 48)
        b = Request([21, 31, 38], 48)
        q.pending.extend([a, b])
        for ids in [[1], [2], [39]]:
            list(q.commit(q.schedule(), [ids]))

        def select(*args):
            return "decode", 4

        select.lookup = (8, 12, 16)
        select.group_limit = 8
        q.select = select
        step = q.schedule()
        self.assertEqual(step.rows, (b, a))
        self.assertEqual(step.lengths(), (4, 12))
        packed, _ = prepare(step)
        self.assertEqual(packed.count[0], 1)
        self.assertEqual(packed.slots[:2], [b.slot, a.slot])
        self.assertEqual(packed.ids[SLOTS + 4 : SLOTS + 16], [2, 1] * 6)
        prev = q.counters["spec_decode_num_draft_tokens"]
        list(q.commit(step, [[5, 6], [1, 2] * 6]))
        self.assertEqual(q.counters["spec_decode_num_draft_tokens"] - prev, 14)
        self.assertEqual((a.accepted, b.accepted), (12, 2))
        self.assertEqual(a.done, 25)
        self.assertEqual(b.done, 5)

    def test_production_mode(self):
        from qweninfer.engine.scheduler import policy_snapshot

        _, fn = policy_snapshot(16384, 16)
        self.assertEqual(fn(0, (3,), False, 16384, 16), ("decode", 7))
        self.assertEqual(fn.lookup, (8, 16, 16))
        _, default = policy_snapshot(18432, 32)
        self.assertEqual(default.lookup, (10, 32, 32))
        self.assertEqual(default.group_limit, 8)
        self.assertEqual(fn(0, (1,) * 12, False, 16384, 16), ("decode", 7))
        _, single = policy_snapshot(16384, 1)
        self.assertFalse(getattr(single, "lookup", None))
        self.assertEqual(single(0, (1,), False, 16384, 1), ("decode", 1))

    def test_lookup_width_checked_before_install(self):
        import tempfile
        from pathlib import Path

        from qweninfer.engine.scheduler import policy_snapshot

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "policy.py"
            f.write_text("def select(*args): return 'decode', 4\nselect.lookup=(4,7,16)")
            with self.assertRaises(ValueError):
                policy_snapshot(8192, 4, f)

    def test_draft_anchored_continuation(self):
        r = Request([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 22, 23, 24, 4, 5, 6], 32)
        r.out = [7]
        r.hint = 8
        self.assertEqual(r.continuation(3, 8), ())
        self.assertEqual(r.continuation(3, 8, 4), (8, 9, 10))
        r.hint = 9
        self.assertEqual(r.continuation(3, 8, 4), ())
        r.hint = TOKEN_COUNT
        self.assertEqual(r.continuation(3, 8, 4), ())
