import argparse
import asyncio
import math
from pathlib import Path

from qweninfer.api.paths import normalize_prefix
from qweninfer.api.server import serve
from qweninfer.cache.resources import AUTO, limit
from qweninfer.config import LIB_DIR
from qweninfer.engine.scheduler import WIDTHS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--cache", type=Path, default=Path("/cache"))
    parser.add_argument("--plan", type=Path, default=LIB_DIR / "plan.so")
    parser.add_argument("--port", type=int, default=19090)
    parser.add_argument(
        "--api-prefix",
        type=normalize_prefix,
        default="",
        help="base path for all routes, replacing /v1 (empty keeps legacy paths)",
    )
    parser.add_argument("--pages", type=int, default=6849)
    parser.add_argument(
        "--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--prefix-checkpoints",
        type=int,
        default=16,
        help="maximum retained prefixes per TP group",
    )
    parser.add_argument(
        "--dram-mib",
        type=limit,
        default=AUTO,
        help="TP-wide DRAM prefix budget in MiB, auto=70%% of available memory, 0 disables",
    )
    parser.add_argument(
        "--ssd-mib",
        type=limit,
        default=0,
        help="TP-wide SSD prefix budget in MiB, disabled by default, auto=80%% of available space",
    )
    parser.add_argument(
        "--ssd-dir", type=Path, help="local directory for anonymous SSD cache files"
    )
    parser.add_argument("--width", type=int, choices=WIDTHS, default=32)
    parser.add_argument("--chunk", type=int, default=18432)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="default chat thinking mode (off unless enabled, request overrides win)",
    )
    parser.add_argument("--prime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--trace", action="store_true", help="log per-step timing and counts"
    )
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument(
        "--tenant-keys", type=Path, help="read-only JSON bearer key to tenant mapping"
    )
    auth.add_argument(
        "--single-tenant",
        action="store_true",
        help="allow prefix sharing on a trusted private endpoint",
    )
    parser.add_argument("--max-inflight", type=int, default=64)
    parser.add_argument("--queue-timeout", type=float, default=60.0)
    parser.add_argument("--health-timeout", type=float, default=10.0)
    parser.add_argument("--write-timeout", type=float, default=15.0)
    parser.add_argument("--max-pending-chunks", type=int, default=64)
    args = parser.parse_args()
    if (
        args.max_inflight < 1
        or args.max_pending_chunks < 1
        or not all(
            math.isfinite(t) and t > 0
            for t in (args.queue_timeout, args.health_timeout, args.write_timeout)
        )
    ):
        parser.error("positive request capacity and finite positive timeouts required")
    if not args.enable_prefix_caching:
        args.prefix_checkpoints = 0
    if not 0 <= args.prefix_checkpoints <= 256:
        parser.error("--prefix-checkpoints must be between 0 and 256")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
