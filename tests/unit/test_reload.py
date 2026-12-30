"""Probe, rejection and rollback behavior, independent of CANN."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from qweninfer.engine.runtime import Runtime


class TestReload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.engine = runtime = Runtime.__new__(Runtime)
        runtime.args = SimpleNamespace(cache=root, plan=root / "plan.so")
        runtime.args.plan.write_bytes(b"initial")
        runtime.revision, _ = runtime.snapshot()
        self.initial = runtime.revision
        runtime.ref = [8, 13]
        runtime.lib = Mock()
        runtime.lib.replace_plan.return_value = 0
        runtime.probe = Mock(return_value=runtime.ref)

    def test_new_and_unchanged(self):
        r = self.engine
        self.assertTrue(r.reload())
        r.lib.replace_plan.assert_not_called()
        r.args.plan.write_bytes(b"new")
        revision, path = r.snapshot()
        self.assertTrue(r.reload())
        self.assertEqual(r.revision, revision)
        r.lib.replace_plan.assert_called_once_with(path)
        self.assertEqual(Path(path.decode()).read_bytes(), b"new")

    def test_reject_before_update(self):
        r = self.engine
        r.args.plan.write_bytes(b"unsupported ABI")
        r.lib.replace_plan.return_value = -1
        self.assertFalse(r.reload())
        self.assertEqual(r.revision, self.initial)
        r.probe.assert_not_called()

    def test_reject_after_probe(self):
        r = self.engine
        r.args.plan.write_bytes(b"incompatible")
        r.probe.side_effect = [[8, 12], r.ref]
        self.assertFalse(r.reload())
        self.assertEqual(r.revision, self.initial)
        self.assertEqual(r.lib.replace_plan.call_count, 2)
        r.lib.replace_plan.assert_called_with(None)

    def test_failed_restore_stops_service(self):
        r = self.engine
        r.args.plan.write_bytes(b"incompatible")
        r.probe.return_value = [9]
        with self.assertRaisesRegex(RuntimeError, "failed to restore"):
            r.reload()


class TestProbe(unittest.TestCase):
    def test_actual_width_and_forced_mismatch(self):
        from qweninfer.engine.runtime import prepare
        from qweninfer.engine.scheduler import policy_snapshot

        run = Runtime.__new__(Runtime)
        run.args = SimpleNamespace(pages=4096, width=16)
        _, run.probe_policy = policy_snapshot(16384, 16)
        lengths = []
        firsts = []

        def predict(step):
            inp, _ = prepare(step)
            if not step.prefill:
                lengths.append(step.lengths())
                if step.regular:
                    firsts.append(inp.slots[0])
            return [[2] for _ in step.rows], None

        run.run = predict
        result = run.probe()
        self.assertEqual(result, [2] * 16)
        self.assertEqual(lengths[:7], [(7,)] * 7)
        self.assertEqual(lengths[7:], [(7, 16)] * 3)
        self.assertEqual(firsts, [0, 1, 0])

        def invalid(step):
            return ([[2], [1, 1]] if step.regular else [[2]]), None

        run.run = invalid
        with self.assertRaisesRegex(RuntimeError, "mixed-width"):
            run.probe()
