"""Fragment boundaries and long-history selection on public, generated data."""

import os
import random
import unittest
from pathlib import Path

from tokenizers import Tokenizer

from qweninfer.models.qwen38.tokenizer import encode, parts
from qweninfer.engine.scheduler import Queue, Request, Step
from qweninfer.engine.runtime import prepare


class LongPrompt(unittest.TestCase):
    def test_parallel_tokenization(self):
        t = Tokenizer.from_file(
            str(Path(os.getenv("MODEL_DIR", "/model")) / "tokenizer.json")
        )
        words = [
            "e\u0301",
            "字",
            "a b",
            "A 5",
            "f'g",
            " we’re",
            "\n\r\n",
            "中한글",
            "🎓",
            "각",
        ]
        words += [item.content for item in t.get_added_tokens_decoder().values()]
        r = random.Random(515)
        for n in [1, 23, 112, 2048]:
            text = "".join(r.choices(words, k=800))
            with self.subTest(n=n):
                self.assertEqual(text, "".join(parts(text, n)))
                self.assertEqual(
                    t.encode(text, add_special_tokens=False).ids, encode(t, text, n)
                )
        self.assertEqual(len(list(parts("我" * 6000, 1000))), 1)

    def test_large_mixed_rows(self):
        from qweninfer.engine.scheduler import policy_snapshot

        for count, hits, wide in [
            (9, 1, 0),
            (9, 2, 2),
            (12, 8, 3),
            (16, 4, 4),
            (17, 10, 0),
            (32, 17, 0),
        ]:
            q = Queue(4096, 32)
            requests = [
                Request([31, 42] * 8 if i < hits else [88] * 16, 64)
                for i in range(count)
            ]
            q.pending.extend(requests)
            q.select = lambda n, *_: ("prefill", n) if n else ("decode", 7)
            for r in requests:
                s = q.schedule()
                self.assertIs(s.rows[0], r)
                list(q.commit(s, [[31 if r.prompt[0] == 31 else 67]]))
            _, q.select = policy_snapshot(18432, 32)
            step = q.schedule()
            self.assertEqual(len(set(step.rows)), count)
            if wide:
                self.assertEqual(step.lengths(), (5,) * (count - wide) + (16,) * wide)
                self.assertTrue(all(step.proposals[-wide:]))
            else:
                self.assertEqual(step.lengths(), (7,) * count)

    def test_resume_after_mixed_prefix(self):
        requests = [
            Request([11 + i] * n, 140, True)
            for i, n in enumerate([4095, 4096, 8191, 65535])
        ]
        q = Queue(4096, 32)
        q.pending.extend(requests)
        q.select = lambda n, *_: ("prefill", min(n, 16384)) if n else ("decode", 7)
        while any(not r.out for r in requests):
            s = q.schedule()
            self.assertTrue(s.prefill)
            r = s.rows[0]
            result = [17] if s.width + r.done == len(r.prompt) else []
            list(q.commit(s, [result]))
        first = (requests[3], requests[0], requests[2], requests[1])
        proposals = ((), (), (42,) * 31, (43,) * 31)
        s = Step(first, False, 32, True, 7, proposals, 2)
        d, _ = prepare(s)
        self.assertEqual(tuple(d.start[:4]), tuple(len(r.prompt) for r in first))
        self.assertEqual(s.lengths(), (7, 7, 32, 32))
        list(q.commit(s, [[19], [20] * 7, [42] * 32, [21]]))
        follow = q.schedule()
        d, _ = prepare(follow)
        self.assertEqual(tuple(d.start[:4]), (4102, 4097, 8223, 65536))
        self.assertEqual(tuple(r.accepted for r in follow.rows), (7, 1, 32, 1))
        self.assertEqual(
            len(set(p for r in first for p in r.pages)), 4096 - len(q.free)
        )


if __name__ == "__main__":
    unittest.main()
