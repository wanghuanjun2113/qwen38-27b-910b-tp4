import unittest

import numpy as np

from qweninfer.weights.draft_pack import H, SHARD, TP, proposal_ids


class Vocabulary(unittest.TestCase):
    def test_compact_partition(self):
        ids = proposal_ids(16384)
        self.assertEqual(ids.size, 65536)
        self.assertEqual(ids.dtype, np.dtype("<i4"))
        self.assertTrue(np.all(np.diff(ids) > 0))
        self.assertTrue(np.all(ids >= 0))
        self.assertLess(int(ids[-1]), SHARD * TP)
        self.assertEqual(H, 5120)
        for index in [0, 95726, 99898, 248044, 248046]:
            self.assertIn(index, ids)
        groups = ids.reshape(-1, 32)
        self.assertTrue(np.all(groups[:, 0] % 32 == 0))
        self.assertTrue(np.all(np.diff(groups, axis=1) == 1))
        self.assertTrue(np.all(groups[:, 0] // SHARD == groups[:, -1] // SHARD))
