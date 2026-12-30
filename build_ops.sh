#!/usr/bin/env bash
# Build the self-contained Ascend operator installer from any working directory.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
exec python3 -I -B "$root/operators/build/package.py" "$@"
