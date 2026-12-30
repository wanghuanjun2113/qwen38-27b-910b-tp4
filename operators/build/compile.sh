#!/usr/bin/env bash
# Run on the Linux ARM64 Docker host. Nothing is compiled in the checkout.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
headers=$(realpath "${CATLASS_ROOT:?Set CATLASS_ROOT to the CATLASS checkout}")
test -d "$headers/include/catlass"
image=$(cat "$repo/release/IMAGE")
out=${1:-"$repo/out/c17-ops"}
[[ $# -le 1 && ! -e $out && ! -L $out ]] || { echo "Pass a fresh output directory" >&2; exit 2; }
mkdir -p "$out"
out=$(realpath "$out")
cpu=()
if [[ -n ${BUILD_CPUS:-} ]]; then cpu+=(--cpuset-cpus "$BUILD_CPUS"); fi
docker run --rm -i --network none "${cpu[@]}" --user "$(id -u):$(id -g)" \
    -v "$repo:/repo:ro" -v "$headers:/catlass:ro" -v "$out:/out" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --entrypoint /bin/bash "$image" -seu <<'BUILD'
[[ $(uname -m) == aarch64 && $(readlink -f /usr/local/Ascend/cann) == /usr/local/Ascend/cann-9.3.0.P253 ]]
export CATLASS_ROOT=/catlass HOME=/tmp TRITON_CACHE_DIR=/tmp/triton ASCEND_CACHE_PATH=/tmp/ascend
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
src=/repo/candidates/17_guarded_state
mkdir -p /tmp/src/ops /tmp/src/native/catlass
cp "$src"/ops/*.py /tmp/src/ops/
cp "$src"/native/catlass/*.{cpp,hpp,sh} /tmp/src/native/catlass/
cd /tmp/src
bash native/catlass/compile.sh
mkdir /out/lib
cp native/catlass/*.so /out/lib/
python3 ops/compile.py /out/obj -j 6
sha256sum ops/*.py native/catlass/*.{cpp,hpp,sh} > /out/SOURCES.sha256
cd /out
[[ $(wc -l < obj/index) -eq 90 && $(find obj -name '*.o' | wc -l) -eq 90 && $(find lib -name '*.so' | wc -l) -eq 11 ]]
sha256sum lib/*.so obj/index obj/*.o > BINARIES.sha256
BUILD
echo "C17 kernels ready in $out"
