"""Check prefill tiles with nonzero live slots and a plan reload, on synthetic IDs."""
import json
from pathlib import Path
from types import SimpleNamespace

from engine.native import ROOT, Runtime
from engine.schedule import CHUNK, Queue, Request, policy_snapshot
from roundtrip import run

a = SimpleNamespace(model=Path("/model"), cache=Path("/cache"), plan=ROOT / "build/plan.so",
                    width=32, pages=6849, prefix_checkpoints=16, eager=False, chunk=CHUNK)
rt = Runtime(a)
rt.start()
try:
    select = policy_snapshot(CHUNK, 32)[1]
    q = Queue(6849, 32, CHUNK, 16)
    bare = Queue(6849, 32, CHUNK)
    bare.select = q.select = select

    def probe(which, ids, slot, cached, tag):
        which.slots.remove(slot)
        which.slots.append(slot)
        r = Request(ids, 1, True, 1)
        result = run(rt, which, r, tag)
        assert r.cached == cached and len(result[0]) == 496640
        assert not which.active and len(which.slots) == 32
        return result

    for j, n in enumerate([2049, 2111, 2175, 2176, 2303, 2493, 4095, 4097, 8193, 16385, 18432, 18433]):
        q.prefix.clear()
        ids = [(i * 53 + n) % 20317 for i in range(n)]
        cut = (n-1)//128*128
        cold = probe(bare, ids, 0, 0, "no-cache")
        assert probe(q, ids, 31, 0, "last-slot") == cold
        assert probe(q, ids, 21, cut, "restore") == cold
        fork = list(ids)
        fork[cut] += 11
        assert probe(q, fork, 17, cut, "fork") == probe(bare, fork, 3, 0, "fork-off")
        assert probe(q, ids, 8, cut, "original") == cold
        print("boundary",n,"ok",flush=True)
        if j==4:
            q.prefix.clear()
            assert rt.lib.replace_plan(b"/cache/qa-abi56.so") != 0
            assert rt.probe() == rt.ref
            assert rt.lib.replace_plan(b"/engine/build/plan.so") == 0
            assert rt.probe() == rt.ref
            assert rt.lib.replace_plan(None) == 0
            assert rt.probe() == rt.ref
            print("reject ABI56, load ABI57, restore ABI57: OK", flush=True)
    q.prefix.clear()
    assert len(q.free)==len(bare.free)==a.pages
    print("all 12 prefill boundaries OK",flush=True)
finally:
    rt.close()

