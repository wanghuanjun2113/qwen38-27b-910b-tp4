"""Public live probe for concurrent forks, invalidation and page ownership on 4 NPU ranks."""

import argparse
import concurrent.futures
import json
import time
from urllib.request import Request, urlopen

if __package__:
    from .endpoints import endpoint
else:
    from endpoints import endpoint


def post(path, body):
    r = Request(
        url + endpoint(path), json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(r, timeout=160) as f:
        return json.load(f)


def counters():
    with urlopen(url + endpoint("/metrics"), timeout=5) as f:
        lines = f.read().decode().splitlines()
    return {
        k: float(v)
        for line in lines
        if "{" not in line and line.startswith(("engine:", "vllm:"))
        for k, v in [line.split()]
    }


def question(first):
    content = f"Print the 100 consecutive positive integers starting at {first}. Use a comma and a space after each number."
    body = {
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return post("/tokenize", body)["tokens"]


def send(option):
    first, salt, count = option
    ids = question(first)
    token = prefix + ids[3:]
    result = post(
        "/v1/completions",
        {
            "prompt": token,
            "temperature": 0,
            "max_tokens": count,
            "ignore_eos": True,
            "cache_salt": salt,
        },
    )
    usage = result["usage"]
    assert usage["prompt_tokens"] == len(token) and usage["completion_tokens"] == count
    hit = usage["prompt_tokens_details"]["cached_tokens"]
    text = result["choices"][0]["text"]
    return hit, text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    prefix = question(12)[:3] + [220] * (1024 - 3)
    assert post("/reset_prefix_cache", {})["ok"]
    before = counters()
    one = send((50, "public", 128))
    assert one[0] == 0 and one[1]
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        future = [pool.submit(send, (50 + i, "public", 256)) for i in range(32)]
        peak = shared = 0
        while not all(f.done() for f in future):
            stats = counters()
            peak = max(peak, stats["vllm:num_requests_running"])
            shared = max(shared, stats["engine:shared_kv_pages"])
            time.sleep(0.03)
        replies = [f.result() for f in future]
    assert all(hit == 1024 for hit, _ in replies)
    check = sum(
        len(text) >= 100
        and ", ".join(str(n) for n in range(first, first + 100)).startswith(text)
        for first, (_, text) in enumerate(replies, 50)
    )
    print(
        json.dumps(
            {
                "maximum_running": peak,
                "maximum_shared_pages": shared,
                "matched_lists": check,
                "first": replies[0][1][:90],
                "last": replies[-1][1][:90],
            }
        )
    )
    assert shared == 8 and peak == 32 and check == 32
    assert send((50, "other", 128))[0] == 0
    assert send((50, "public", 128)) == (1024, one[1])
    assert post("/reset_prefix_cache", {})["ok"]
    assert send((50, "public", 128)) == one
    after = counters()
    assert after["vllm:kv_cache_usage_perc"] == 0
    for name, amount in after.items():
        if name.startswith("engine:") or "prefix_cache" in name:
            print(
                name,
                amount - before.get(name, 0) if name.endswith("_total") else amount,
            )
    print("concurrent-check OK")
