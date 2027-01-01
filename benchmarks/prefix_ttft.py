"""Compare cold and reused chat prefixes on a local QwenInfer instance."""

import argparse
import http.client
import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qweninfer.api.paths import DEFAULT_API_PREFIX, api_path, normalize_prefix


def post(conn, route, payload):
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    conn.request("POST", route, payload, headers)
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"{route} HTTP {response.status}: {response.read()[:300]!r}")
    return response


def make_request(conn, size, prefix):
    rng = random.Random(3100000 + size)
    rooms = "Olive Cedar Pine Maple Birch Oak Willow Lotus Iris Hazel".split()
    actions = [
        "completed inspection",
        "replaced a valve",
        "ordered new equipment",
        "received a shipment",
        "updated the log",
        "checked the labels",
        "reviewed the inventory",
        "cleaned the shelf",
    ]
    lines = [
        f"{i:04d} | {rng.choice(rooms)} | {rng.choice(actions)} | {rng.randrange(1, 100)} units"
        for i in range(1, size // 10)
    ]
    salt = uuid.uuid4().hex

    def encode(n, extra=0):
        text = (
            "Read this warehouse record and answer the question at the end.\n"
            + "\n".join(lines[:n])
            + "\nEnd of records."
            + " OK" * extra
            + "\nThe verification code for this log is ORBIT-4729. "
            "What is the verification code? Reply with the code only."
        )
        body = dict(
            model="qwen3.6",
            messages=[dict(role="user", content=text)],
            chat_template_kwargs={"enable_thinking": False},
            temperature=0,
            max_completion_tokens=32,
            stream=True,
            stream_options={"include_usage": True},
            cache_salt=salt,
        )
        payload = json.dumps(body, separators=(",", ":")).encode()
        return payload, json.load(post(conn, api_path(prefix, "/tokenize"), payload))["count"]

    # Calibrate against the actual chat template before starting the clock.
    lo, hi = 0, len(lines)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if encode(mid)[1] <= size:
            lo = mid
        else:
            hi = mid
    payload, count = encode(lo, size - encode(lo)[1])
    if count != size:
        raise RuntimeError(f"unexpected tokenized length {count}")
    return payload


def measure(conn, payload, prefix):
    first = finish = usage = None
    parts = []
    done = False
    start = time.perf_counter_ns()
    with post(conn, api_path(prefix, "/v1/chat/completions"), payload) as response:
        for line in response:
            received = time.perf_counter_ns()
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                continue
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            if not event["choices"]:
                usage = event["usage"]
                continue
            choice = event["choices"][0]
            if text := choice["delta"].get("content"):
                first = first or received
                parts.append(text)
            finish = choice["finish_reason"]
    if not (
        first
        and done
        and usage
        and finish == "stop"
        and "".join(parts).strip() == "ORBIT-4729"
    ):
        raise RuntimeError("incomplete stream or incorrect answer")
    return (
        (first - start) / 1e6,
        usage["prompt_tokens"],
        usage["prompt_tokens_details"]["cached_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=os.getenv("PORT", "19094"))
    parser.add_argument(
        "--api-prefix", type=normalize_prefix, default=os.getenv("API_PREFIX", DEFAULT_API_PREFIX)
    )
    args = parser.parse_args()
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=90)
    try:
        for size in (2048, 8192):
            payload = make_request(conn, size, args.api_prefix)
            cold, n1, hits1 = measure(conn, payload, args.api_prefix)
            warm, n2, hits2 = measure(conn, payload, args.api_prefix)
            if (n1, n2, hits1, hits2) != (size, size, 0, size - 128):
                raise RuntimeError(
                    f"expected {size} tokens and 0/{size - 128} cached, got {n1}/{n2} and {hits1}/{hits2}"
                )
            print(
                json.dumps(
                    dict(
                        input_tokens=size,
                        cached_tokens=hits2,
                        miss_ms=round(cold, 3),
                        hit_ms=round(warm, 3),
                        reduction_pct=round(100 * (1 - warm / cold), 2),
                    )
                )
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
