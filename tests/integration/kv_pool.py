"""Run only on an idle test instance with 1 checkpoint, 320 MiB DRAM, 1024 MiB SSD.

This test clears the shared prefix cache. It never accesses tenant keys or model files.
"""

import argparse
import http.client
import json
import time

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint


def main(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)

    def call(path, body=None):
        conn.request(
            "GET" if body is None else "POST",
            endpoint(path),
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        payload = response.read()
        assert response.status == 200, (path, response.status, payload[:100])
        return payload.decode()

    def metrics():
        return {
            k[7:]: int(float(v))
            for k, v in (
                s.split()
                for s in call("/metrics").splitlines()
                if s.startswith("engine:") and "{" not in s and len(s.split()) == 2
            )
        }

    def reset():
        assert json.loads(call("/reset_prefix_cache", {}))["ok"]
        m = metrics()
        assert not any(
            m["kv_pool_" + name]
            for name in ("dram_used_bytes", "ssd_used_bytes", "io_buffer_bytes")
        )
        assert m["prefix_entries"] == 0

    def run(
        tag, expect=None, *, branch=0, length=2048, salt="test", user="a", **options
    ):
        ids = [35 + tag] + [33 + i % 57 for i in range(length - 1)]
        n = (length - 1) // 128 * 128
        ids[n] += branch
        before = metrics()
        body = {
            "prompt": ids,
            "max_tokens": 16,
            "ignore_eos": True,
            "skip_special_tokens": False,
            "user": user,
            "cache_salt": salt,
            **options,
        }
        answer = json.loads(call("/v1/completions", body))
        m = metrics()
        deadline = time.monotonic() + 30
        while m["kv_pool_pending_stores"]:
            assert time.monotonic() < deadline, "spill did not drain"
            time.sleep(0.01)
            m = metrics()
        usage = answer["usage"]
        assert usage["prompt_tokens"] == length and usage["completion_tokens"] == 16
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert cached == (n if expect else 0), (tag, expect, cached)
        for tier in ("dram", "ssd"):
            k = "kv_pool_" + tier + "_"
            assert m[k + "used_bytes"] <= m[k + "capacity_bytes"]
            for field, delta in (
                ("hits_total", 1),
                ("hit_tokens_total", n),
                ("errors_total", 0),
            ):
                assert m[k + field] - before[k + field] == (
                    delta if tier == expect else 0
                ), (tag, tier, field)
        assert (
            m["prefill_tokens_total"] - before["prefill_tokens_total"]
            == length - cached
        )
        choice = answer["choices"][0]
        assert choice["finish_reason"] == "length"
        return choice["text"]

    try:
        m = metrics()
        assert m["prefix_capacity"] == 1
        assert m["kv_pool_dram_capacity_bytes"] == 320 << 20
        assert m["kv_pool_ssd_capacity_bytes"] == 1024 << 20
        reset()
        a = run(0)
        assert run(0, "hbm") == a
        b = run(1)
        assert run(0, "dram") == a
        assert run(1, "dram") == b
        run(2)
        assert run(0, "ssd") == a
        run(0, user="b")
        run(0, salt="different")
        assert run(0, "ssd") == a
        reset()
        opts = {"temperature": 0.65, "top_k": 20, "top_p": 0.9, "seed": 131}
        alt = run(0, branch=1, **opts)
        reset()
        run(0)
        run(1)
        run(2)
        before = metrics()
        assert run(0, "ssd", branch=1, **opts) == alt
        after = metrics()
        assert after["prefix_forks_total"] == before["prefix_forks_total"] + 1
        reset()
        a = run(0, length=8192)
        b = run(1, length=8192)
        assert run(0, "ssd", length=8192) == a
        assert run(1, "ssd", length=8192) == b
        reset()
        assert json.loads(call("/health"))["ready"]
        print(
            "OK: HBM, DRAM, SSD, isolation, speculative fork, seeded sampling, 8K swaps, reset"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    main(parser.parse_args().port)
