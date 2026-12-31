#!/usr/bin/env bash
# Build the runtime in the pinned ARM64 image after installing the operators.
set -euo pipefail
if [[ $# -ne 1 && $# -lt 3 && ${2:-} != --runtime-only ]]; then
    echo "Usage: bash scripts/build.sh DATA_ROOT [--runtime-only | TEST_NAME TEST_SOURCE [flags...]]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")/../csrc" && pwd -P)
: "${1:?DATA_ROOT required}" "${ASCEND_HOME_PATH:?CANN environment required}"
mkdir -p "$1/lib"
root=$(cd "$1" && pwd -P)
shift
lib=$root/lib
ops=$root/ops/lib
python_lib=$(python3 -c "import sysconfig;print(sysconfig.get_path('purelib'))")
fla=$python_lib/fla_npu/opp/vendors/fla_npu_transformer/op_api
stage=$(mktemp -d "$lib/.build.XXXXXXXX")
trap 'rm -r -- "$stage"' EXIT
cann_compile() {
    g++ -std=c++17 -fopenmp -O3 -fPIC -Wall -Wextra -Wno-deprecated-declarations \
        -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/include/aclnnop" \
        -I"$fla/include" -I"$fla/include/aclnnop" \
        -Wl,-z,defs,-Bsymbolic-functions -L"$ASCEND_HOME_PATH/lib64" \
        -L"$fla/lib" -Wl,-rpath,"$fla/lib" -L"$ops" -Wl,-rpath,"\$ORIGIN/../ops/lib" \
        "$@" -Wl,--no-as-needed -lcust_opapi -lopapi -lnnopbase -lhccl -lascendcl -ldl -pthread
}

if (( $# )) && [[ $1 != --runtime-only ]]; then
    name=$1
    shift
    [[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid test name" >&2; exit 2; }
    cann_compile -o "$stage/$name" "$@"
    mv "$stage/$name" "$lib/"
    exit 0
fi

links=()
for mod in w8 small rendezvous project swiglu chain prompt decode collected join words; do
    [[ -s $ops/$mod.so ]] || { echo "Missing operator: $ops/$mod.so" >&2; exit 1; }
    # core.so opens w8.so and small.so explicitly during initialization.
    if [[ $mod != w8 && $mod != small ]]; then links+=("-l:$mod.so"); fi
done
# Independent translation units. Reap both before publishing or removing the stage.
cann_compile -o "$stage/core.so" -shared "$src/runtime/core.cpp" &
core_pid=$!
status=0
cann_compile -o "$stage/plan.so" -shared "$src/model/plan.cpp" "${links[@]}" || status=$?
wait "$core_pid" || status=$?
(( status == 0 )) || exit "$status"
if [[ ${1:-} == --runtime-only ]]; then
    mv "$stage"/{core,plan}.so "$lib/"
    exit 0
fi
torch=$python_lib/torch
g++ -std=c++20 -O2 -fPIC -shared "$src/preprocessing/resize.cpp" \
    -I"$torch/include" -L"$torch/lib" -Wl,-z,defs,-rpath,"$torch/lib" -ltorch_cpu -lc10 \
    -o "$stage/resize.so"
mv "$stage"/{core,plan,resize}.so "$lib/"
