import unittest

from qweninfer.engine.runtime import prepare
from qweninfer.engine.scheduler import TOKEN_COUNT, Queue, Request, Sampling, Step, policy_snapshot


class SamplingConfig(unittest.TestCase):
    def test_defaults(self):
        for opts in (
            {},
            {"temperature": 0, "top_p": 0.7, "top_k": 8},
            {"temperature": 1e6, "top_k": 1},
        ):
            self.assertIsNone(Sampling.parse(opts))
        for k in [-1, 0, TOKEN_COUNT]:
            x = Sampling.parse({"temperature": 0.75, "top_k": k, "seed": 0})
            self.assertEqual(x, Sampling(0.75, 1, TOKEN_COUNT, 0))

    def test_aliases(self):
        params = {"temperature": 1, "topK": 8, "topP": 0.6, "seed": 0}
        self.assertEqual(Sampling.parse(params), Sampling(1, 0.6, 8, 0))
        for other in [{"top_k": 8}, {"top_p": 0.6}]:
            with self.assertRaises(ValueError):
                Sampling.parse(params | other)

    def test_invalid(self):
        for name, values in [
            ("temperature", [float("inf"), float("nan"), 10**400, False, None, -0.5]),
            ("top_k", [True, -3, 248078, 4.0]),
            ("top_p", [None, -0.1, 0, True, 1.1]),
            ("seed", [2**63, -(2**63) - 1, 2.1, False]),
        ]:
            for val in values:
                with self.subTest(name=name, value=val), self.assertRaises(ValueError):
                    Sampling.parse({name: val})

    def test_remap(self):
        a = Request([10, 11], 18, sampling=Sampling(0.6, 0.98, 32, -4))
        b = Request([23], 18, sampling=Sampling(1.0, 0.9, 7, 12))
        c = Request([19], 18)
        for i, r in enumerate([a, b, c]):
            r.slot = i
            r.done = 1
            r.out = [4] * (i + 1)
        step = Step((c, b, a), False, 16, True, 4, ((), (), (1,) * 15), 2)
        inp, _ = prepare(step)
        self.assertEqual([x.k for x in inp.draws[:3]], [0, 7, 32])
        self.assertEqual([x.position for x in inp.draws[:3]], [0, 2, 1])
        self.assertEqual(inp.draws[2].seed, 2**64 - 4)

    def test_width(self):
        for temp, n in [(0, 7), (0.8, 4)]:
            q = Queue(6849, 32)
            _, q.select = policy_snapshot(q.chunk, q.width)
            r = Request(
                [17, 38, 21], 48, sampling=Sampling.parse({"temperature": temp})
            )
            q.pending.append(r)
            list(q.commit(q.schedule(), [[13]]))
            step = q.schedule()
            self.assertEqual(step.width, n)
            list(q.commit(step, [[27, 14]]))
            inp, _ = prepare(q.schedule())
            self.assertEqual(inp.draws[0].position, 3 if temp else 0)
