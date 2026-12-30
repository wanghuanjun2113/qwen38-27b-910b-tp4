#!/usr/bin/env bash
# For an unpacked, verified build. Keep the original package as a rollback point.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(cd "$src/../.." && pwd -P)
export CACHE_DIR=${CACHE_DIR:-$root/cache/$(basename "$src")}
: "${GPUS:?set GPUS to the assigned TP4 group}"
if [[ ! -f "$CACHE_DIR/images/manifest.json" || ! -f "$CACHE_DIR/vision/position.npy" || ! -f "$CACHE_DIR/draft/3.idx" || ! -f "$CACHE_DIR/coefficients/3.idx" ]]; then
    if [[ -f "$root/CHECKSUMS" ]]; then
        (cd "$root" && sha256sum -c --quiet CHECKSUMS)
        defaults="$root/cache/$(basename "$src")"
        if [[ "$CACHE_DIR" != "$defaults" ]]; then
            mkdir -p "$CACHE_DIR/obj"
            cp -a "$defaults/obj/." "$CACHE_DIR/obj/"
        fi
        PACK_ONLY=1 bash "$src/tools/offline.sh"
    else
        bash "$src/tools/offline.sh"
    fi
fi
exec bash "$src/tools/device.sh" "$@"
