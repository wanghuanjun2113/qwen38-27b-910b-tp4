"""Atomically install one trusted local component. Run on the Docker host."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


def inspect(name):
    return json.loads(subprocess.check_output(["docker", "inspect", name]))[0]


def install(path, data):
    staging = path.with_suffix(".pending")
    staging.write_bytes(data)
    os.replace(staging, path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("container")
    p.add_argument("port", type=int)
    p.add_argument("component", choices=("policy", "plan"))
    p.add_argument("file", type=Path)
    args = p.parse_args()
    info = inspect(args.container)
    mounts = {
        m["Destination"]: Path(m["Source"]).resolve()
        for m in info["Mounts"]
        if m.get("Type") == "bind"
    }
    root = mounts.get("/data")
    if not info["State"]["Running"] or not root or mounts.get("/engine") != root / "app":
        raise SystemExit("Expected a running QwenInfer container with /data and /engine mounts")
    # The running container owns the prefix. Older launchers did not set one.
    prefix = next(
        (
            v.removeprefix("API_PREFIX=")
            for v in info["Config"]["Env"]
            if v.startswith("API_PREFIX=")
        ),
        "",
    )
    url = f"http://127.0.0.1:{args.port}{prefix}/health"

    def status():
        try:
            with urlopen(url, timeout=5) as res:
                return json.load(res)
        except HTTPError as exc:
            if exc.code != 503:
                raise
            info = json.load(exc)
            if info.get("reason") != "updating":
                raise
            return info

    key, name = (
        ("policy", "app/qweninfer/engine/policy.py")
        if args.component == "policy"
        else ("revision", "lib/plan.so")
    )
    path = root / name
    lock = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replace(args, info, status, key, path)
    finally:
        os.close(lock)


def replace(args, info, status, key, path):
    old, new = path.read_bytes(), args.file.read_bytes()
    before = status()
    if before["updating"] or before[key] != digest(old):
        raise SystemExit("Finish the current update or reconcile the component with /health first")
    if new == old:
        print("unchanged", digest(old))
        return
    started = time.monotonic()
    install(path, new)
    try:
        subprocess.run(
            ["docker", "kill", "--signal", "HUP", info["Id"]], check=True, stdout=subprocess.DEVNULL
        )
        while True:
            time.sleep(0.03)
            current = status()
            if not current["updating"] and current["last_update"] != before["last_update"]:
                break
        if current[key] != digest(new) or not current["last_update"]["ok"]:
            raise RuntimeError("component rejected")
    except BaseException:
        install(path, old)
        raise
    print(
        json.dumps(
            dict(
                component=args.component,
                old=before[key],
                new=current[key],
                seconds=time.monotonic() - started,
                service=current["last_update"],
            )
        )
    )


if __name__ == "__main__":
    main()
