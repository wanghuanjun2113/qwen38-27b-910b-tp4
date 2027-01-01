"""HTTP paths shared by the launcher, server and local clients. Standard library only."""

import os
import re

DEFAULT_API_PREFIX = "/rest/netrsn/v1/netrsn-qwenlarge"


def normalize_prefix(value):
    """An empty prefix selects the original mixed /v1 and unversioned routes."""
    if value == "":
        return ""
    prefix = value.rstrip("/")
    if not prefix.startswith("/") or any(
        part in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._~-]+", part)
        for part in prefix[1:].split("/")
    ):
        raise ValueError("expected an absolute API path with nonempty, URL-safe segments")
    return prefix


def api_path(prefix, route):
    return prefix + route.removeprefix("/v1") if prefix else route


def launcher_prefix():
    return normalize_prefix(os.getenv("API_PREFIX", DEFAULT_API_PREFIX))


if __name__ == "__main__":
    try:
        print(launcher_prefix())
    except ValueError as exc:
        raise SystemExit(f"invalid --api-prefix: {exc}") from None
