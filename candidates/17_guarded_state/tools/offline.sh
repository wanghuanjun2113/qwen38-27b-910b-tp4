#!/usr/bin/env bash
# Build for 20002. This container has no access to an NPU.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(cd "$src/../.." && pwd -P)
task=$(basename "$root")
cache=${CACHE_DIR:-$root/cache/$(basename "$src")}
model=${MODEL_DIR:-/home/models/Qwen3.8-27B-W8A8}
mkdir -p "$cache"
image=quay.io/ascend/vllm-ascend@sha256:5e043eb84ab423dfaec5deb437bd3fa9d254a7278c2f466250f36fab60a3358f
docker run --rm --name "s4_${task}_prepare" --network none -e PACK_ONLY="${PACK_ONLY:-0}" --cpuset-cpus="${BUILD_CPUS:-72-95}" \
    --memory=9500000000 --memory-swap=9500000000 \
    -v "$src:/engine" -v "$cache:/cache" -v "$model:/model:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -w /engine \
    --entrypoint /bin/bash "$image" tools/prepare.sh
