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
python3 -B - <<'PY'
import ctypes
import aiohttp, jinja2, jsonschema, llguidance, numpy, PIL, tokenizers
from qweninfer.config import LIB_DIR
for library in ("core.so", "plan.so", "resize.so"):
    handle = ctypes.CDLL(str(LIB_DIR / library), mode=ctypes.RTLD_GLOBAL)
    if library == "core.so":
        handle.execute_controlled
PY
python3 -B -m qweninfer --help >/dev/null
