#!/usr/bin/env bash
# Run inside the ARM64 image with the target directory mounted read/write.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
pkg="$root/dist/qweninfer-ops-910b4-aarch64.run"
[[ -f $pkg ]] || { echo "Run ./build_ops.sh on the host first." >&2; exit 1; }
exec bash "$pkg" "$@"
