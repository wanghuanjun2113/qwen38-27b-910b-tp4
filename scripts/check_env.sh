#!/usr/bin/env bash
# Invoked by install.sh inside the pinned image.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash /data/ops.run --install-path /data
bash /data/ops.run --verify --install-path /data
if [[ $1 == source ]]; then
    bash /src/scripts/build.sh /data
else
    bash /src/scripts/build.sh /data --runtime-only
fi
export LD_LIBRARY_PATH="/data/ops/lib:${LD_LIBRARY_PATH:-}"
# Loading CANN in a device-free container can wait for an unavailable driver.
# Check all dynamic relocations and entry points. --check also runs constructors.
LC_ALL=C python3 -B - "${2:-1}" <<'PY'
import ctypes
import subprocess
import sys
import aiohttp, jinja2, jsonschema, llguidance, numpy, PIL, tokenizers
from qweninfer.config import LIB_DIR

entries = {
    "core.so": "initialize state_sizes execute execute_controlled prefix_layout transfer_prefix restore_dram encode_image replace_plan watch_failures shutdown_engine",
    "plan.so": "plan_abi forward",
    "resize.so": "resize_rgb",
}
for library, required in entries.items():
    path = str(LIB_DIR / library)
    deps = subprocess.check_output(["ldd", "-r", path], text=True, stderr=subprocess.STDOUT)
    if "not found" in deps or "undefined symbol" in deps:
        raise SystemExit(f"Unresolved dependency in {library}: {deps}")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    missing = set(required.split()) - {row.split()[-1] for row in symbols.splitlines() if row.strip()}
    if missing:
        raise SystemExit(f"Missing symbols in {library}: {sorted(missing)}")
    if sys.argv[1] == "1":
        handle = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        for symbol in required.split():
            getattr(handle, symbol)
PY
python3 -B -m qweninfer --help >/dev/null
