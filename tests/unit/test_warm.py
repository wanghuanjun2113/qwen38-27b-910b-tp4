"""Capture workloads use legal states and do not persist any requests."""

import unittest
from types import SimpleNamespace
from collections import Counter
from qweninfer.engine.runtime import Runtime, prepare
from qweninfer.engine.scheduler import policy_snapshot, PAGE


class Warm(unittest.TestCase):
    def test_shapes(self):
        rt = Runtime.__new__(Runtime)
        rt.args = SimpleNamespace(cache=None, width=32, pages=4096, chunk=18432)
        _, rt.probe_policy = policy_snapshot(18432, 32)
        seen = Counter()

        def run(s):
            prepare(s)
            for r, w in zip(s.rows, s.lengths(), strict=True):
                self.assertLessEqual(r.done + w, len(r.pages) * PAGE)
            if not s.prefill:
                seen[(len(s.rows), s.width, s.regular, s.source)] += 1
            return [[17] * (1 if s.prefill else w) for w in s.lengths()], None

        rt.run = run
        rt.prime()
        self.assertEqual(len(seen), 76)
        self.assertEqual(seen[32, 7, 0, 7], 1)
        self.assertEqual(seen[8, 32, 0, 2], 1)
        self.assertEqual(seen[11, 16, 9, 5], 1)
        self.assertEqual(seen[14, 16, 11, 5], 1)
        self.assertEqual(sum(seen.values()), 90)
        self.assertEqual(set(seen.values()), {1, 2})
        self.assertEqual(seen[8, 32, 4, 7], 1)
        self.assertEqual(seen[4, 7, 0, 7], 2)
        self.assertEqual(seen[16, 7, 0, 7], 1)
