"""Probe Linux host resources. Also invoked by docker/run.sh before mounting a disk."""

import os
import re
import resource
import sys
from pathlib import Path

MIB = 1 << 20
AUTO = "auto"


def limit(value):
    if value == AUTO:
        return AUTO
    if not re.fullmatch(r"0|[1-9][0-9]{0,11}", value):
        raise ValueError("expected auto or a nonnegative integer in MiB")
    return int(value)


def available_memory(meminfo=Path("/proc/meminfo"), group=Path("/sys/fs/cgroup")):
    # MemFree excludes reclaimable filesystem cache. Respect a tighter container
    # budget as well, using the current charge rather than the host's capacity.
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    else:
        raise OSError("MemAvailable unavailable")
    for maximum, usage in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        if (group / maximum).is_file():
            cap = (group / maximum).read_text().strip()
            if cap != "max":
                available = min(available, int(cap) - int((group / usage).read_text()))
            break
    return max(0, available)


def ssd_file_limit(held=0):
    """Keep at least half the non-engine slots for clients and other runtime I/O."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return sys.maxsize
    path = "/proc/self/fd" if sys.platform == "linux" else "/dev/fd"
    # The transient directory FD makes this estimate slightly conservative.
    return max(0, (soft - len(os.listdir(path)) + held) // 2)


def disk_free(directory):
    fs = os.statvfs(directory)
    return fs.f_bavail * fs.f_frsize


def ssd_mounts(mountinfo=Path("/proc/self/mountinfo"), devices=Path("/sys/dev/block")):
    """Only real, writable, local block filesystems with a non-rotating queue."""
    for line in mountinfo.read_text().splitlines():
        mount, _, kind = line.partition(" - ")
        parts = mount.split()
        if len(parts) < 6 or not kind.startswith(("ext4 ", "xfs ", "btrfs ", "f2fs ")):
            continue
        if "rw" not in parts[5].split(","):
            continue
        name = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), parts[4])
        if name.startswith(("/boot/", "/dev/", "/proc/", "/sys/")) or name == "/boot":
            continue
        device = (devices / parts[2]).resolve()
        if (device / "partition").exists():
            device = device.parent
        try:
            if (device / "queue/rotational").read_text().strip() == "0":
                yield Path(name)
        except OSError:
            continue


def choose_disk(directory=None, fallback=None):
    if directory is not None:
        directory = Path(directory)
        if not directory.is_absolute():
            raise ValueError("SSD directory must be absolute")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not directory.is_dir() or not os.access(directory, os.W_OK | os.X_OK):
            raise ValueError("SSD directory not writable")
        return directory.resolve()
    best, largest = None, 0
    for mount in ssd_mounts():
        try:
            if not mount.is_dir() or any(c in str(mount) for c in ":\n\r"):
                continue
            if not os.access(mount, os.W_OK | os.X_OK):
                if (
                    not fallback
                    or not Path(fallback).is_dir()
                    or mount.stat().st_dev != Path(fallback).stat().st_dev
                    or not os.access(fallback, os.W_OK | os.X_OK)
                ):
                    continue
                mount = Path(fallback)
            free = disk_free(mount)
            if free > largest:
                best, largest = mount, free
        except OSError:
            continue
    return best


def budget(amount, available, percent):
    """Return byte quota and free-space floor. Neither reserves storage."""
    if amount != AUTO:
        return amount * MIB, 0
    capacity = available * percent // (100 * MIB) * MIB
    return capacity, available - capacity


if __name__ == "__main__":
    try:
        target = choose_disk(sys.argv[1] or None, sys.argv[2])
        if target:
            print(target)
    except (ValueError, OSError) as err:
        raise SystemExit(f"KV pool: {err}") from err
