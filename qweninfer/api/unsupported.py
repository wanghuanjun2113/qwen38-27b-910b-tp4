"""Bounded, metadata-only error log for ignored request options."""

import fcntl
import json
import logging
import os
from datetime import datetime, timezone

from qweninfer.config import HOME

LOG_FILE = HOME / "logs" / "unsupported-params.log"
MAX_BYTES = 100 * 1024 * 1024
# JSON escapes CR and LF, but some log readers also split on Unicode line breaks.
_LINE_BREAKS = {c: f"\\u{c:04x}" for c in (0x85, 0x2028, 0x2029)}


def log_unsupported(route, fields):
    """Runs on a worker. Lock the directory so a rename cannot split the lock."""
    path = LOG_FILE
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Each line is bounded even for a very large request. Never log
            # the request, credentials, or the values of these options.
            for i in range(0, len(fields), 64):
                entry = {
                    "time": datetime.now(timezone.utc).isoformat(
                        timespec="milliseconds"
                    ),
                    "level": "ERROR",
                    "event": "unsupported_parameters_ignored",
                    "path": route,
                    "fields": fields[i : i + 64],
                }
                text = json.dumps(entry, ensure_ascii=False).translate(_LINE_BREAKS)
                line = (text + "\n").encode("utf-8", "backslashreplace")
                if path.is_file() and path.stat().st_size + len(line) > MAX_BYTES:
                    previous = path.with_name(path.name + ".1")
                    if previous.exists():
                        previous.replace(path.with_name(path.name + ".2"))
                    path.replace(previous)
                flags = (
                    os.O_CREAT
                    | os.O_APPEND
                    | os.O_WRONLY
                    | os.O_NOFOLLOW
                    | os.O_NONBLOCK
                )
                with os.fdopen(os.open(path, flags, 0o600), "ab") as fp:
                    fp.write(line)
        finally:
            os.close(lock)
    except OSError as exc:
        logging.getLogger(__name__).error(
            "Cannot write unsupported parameter log (errno %s)", exc.errno
        )
