"""Check the draft coverage at page boundaries, with all target KV positions unchanged."""

import random
import unittest

from qweninfer.engine.runtime import prepare
from qweninfer.engine.scheduler import Request, Step, CONTEXT, PAGE


class DraftWindow(unittest.TestCase):
    def test_coverage(self):
        rng = random.Random(98)
        totals = set(range(1, 8310))
        totals.update(
            n * j + off
            for n in [16384, 18432, 256]
            for j in range(1, 9)
            for off in [-257, -128, -1, 0, 1, 121, 129, 257]
        )
        totals.update(rng.randrange(512, CONTEXT) for _ in range(12000))
        for n in totals:
            if n <= 0 or n >= CONTEXT:
                continue
            suffix = ((n - 1) // PAGE - 30) * PAGE if (n - 1) // PAGE > 32 else 0
            first = 0
            pieces = []
            while first < n:
                m = min(
                    rng.choice([1024, 4096, 16384, 18432, rng.randrange(10, 18433)]),
                    n - first,
                )
                lo = min(m, max(0, suffix - first))
                if lo and first < 2 * PAGE:
                    pieces.append((first, min(first + m, 2 * PAGE)))
                if lo < m:
                    pieces.append((first + lo, first + m))
                if first + m == n:
                    self.assertLess(lo, m)
                first += m
            actual = []
            for a, b in pieces:
                if actual and actual[-1][1] == a:
                    actual[-1] = (actual[-1][0], b)
                else:
                    actual.append((a, b))
            intended = [(0, n)] if not suffix else [(0, 256), (suffix, n)]
            self.assertEqual(actual, intended)
            for end in (n - 1, n, n + 1, min(n + 1024, CONTEXT - 1)):
                skip = max(end // PAGE - 32, 0)
                self.assertGreaterEqual((2 + skip) * PAGE, suffix)
                self.assertLessEqual((end - skip * PAGE + 32 + 127) // 128, 34)

    def test_metadata(self):
        q = Request([1] * 32767, 256, True)
        q.pages = list(range(260))
        q.slot = 0
        for place, size in [(0, 16384), (16384, 16383)]:
            q.done = place
            desc, _ = prepare(Step((q,), True, size, True))
            self.assertEqual((desc.past[0], desc.start[0]), (32766, place))


if __name__ == "__main__":
    unittest.main()
