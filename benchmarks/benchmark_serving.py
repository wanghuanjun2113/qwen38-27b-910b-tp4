"""Loopback-only development benchmark with fixed input and output token counts."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qweninfer.api.paths import DEFAULT_API_PREFIX, api_path, normalize_prefix


def request(i, args):
    # Unique first token and salt keep each synthetic request cold within a run.
    ids = [32 + i % 64] + [17] * (args.input_len - 1)
    body = dict(
        prompt=ids,
        temperature=0,
        max_tokens=args.output_len,
        stream=True,
        stream_options={"include_usage": True},
        ignore_eos=True,
        cache_salt=f"{args.run_id}-{i}",
    )
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    req = Request(
        f"http://127.0.0.1:{args.port}" + api_path(args.api_prefix, "/v1/completions"),
        json.dumps(body).encode(),
        headers,
    )
    client = build_opener(ProxyHandler({}))
    start = time.monotonic()
    first = last = usage = None
    done = False
    with client.open(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            now = time.monotonic()
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            if "usage" in data:
                usage = data["usage"]
            for choice in data["choices"]:
                if choice["text"] and first is None:
                    first = now
                if choice["finish_reason"] == "length":
                    last = now
    if not (done and first and last and usage):
        raise RuntimeError(f"request {i}: incomplete response")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (
        args.input_len,
        args.output_len,
    ):
        raise RuntimeError(f"request {i}: unexpected token counts")
    return 1000 * (first - start), 1000 * (last - first) / (args.output_len - 1)


def stats(values):
    return dict(
        mean=statistics.mean(values),
        p95=sorted(values)[math.ceil(0.95 * len(values)) - 1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=19094)
    parser.add_argument("--input-len", type=int, default=2048)
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, help="default: 4 times concurrency")
    parser.add_argument(
        "--api-prefix", type=normalize_prefix, default=os.getenv("API_PREFIX", DEFAULT_API_PREFIX)
    )
    args = parser.parse_args()
    if args.requests is None:
        args.requests = 4 * args.concurrency
    if (
        not 1 <= args.port <= 65535
        or min(args.concurrency, args.requests, args.input_len) < 1
    ):
        parser.error("invalid port, concurrency, request count or input length")
    if args.output_len < 2 or args.input_len + args.output_len > 131072:
        parser.error("need at least 2 output tokens and up to 131072 total tokens")
    args.run_id = time.time_ns()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda i: request(i, args), range(args.requests)))
    elapsed = time.monotonic() - start
    ttft, tpot = zip(*results)
    print(
        json.dumps(
            dict(
                **vars(args),
                ttft_ms=stats(ttft),
                tpot_ms=stats(tpot),
                output_tokens_per_second=args.requests * args.output_len / elapsed,
                elapsed_seconds=elapsed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
