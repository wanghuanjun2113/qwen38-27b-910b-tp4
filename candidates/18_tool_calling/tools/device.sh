#!/usr/bin/env bash
# Run on 41_20002, in the task directory, with an explicit set of four available devices.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd -P)
root=$(cd "$src/../.." && pwd -P)
task=$(basename "$root")
devs=${GPUS:?choose a free NUMA group in hosts.toml}
case "$devs" in
  0,1,2,3) cpus=128-255 ;;
  4,5,6,7) cpus=0-127 ;;
  *) echo "invalid TP4 group" >&2; exit 2;;
esac
first=${devs%%,*}
port=${PORT:-$((19090+first))}
name="s4_${task}_native_${first}"
locks=/tmp/s4_locks
cache=${CACHE_DIR:-$root/cache/$(basename "$src")}
media=${MEDIA_ROOT:-}
model=${MODEL_DIR:-/home/models/Qwen3.8-27B-W8A8}
image=quay.io/ascend/vllm-ascend@sha256:5e043eb84ab423dfaec5deb437bd3fa9d254a7278c2f466250f36fab60a3358f
mkdir -p "$locks" "$cache"/{tmp,home,ascend,plans}
taken=()
args=()
cleanup() {
    if docker inspect "$name" >/dev/null 2>&1; then
        echo "retaining locks while $name exists" >&2
        return
    fi
    for d in "${taken[@]}"; do
        if grep -qx "container=$name" "$d/owner"; then
            rm "$d/owner"
            rmdir "$d"
        fi
    done
}
trap cleanup EXIT
if docker inspect "$name" >/dev/null 2>&1 || [[ -n $(ss -Hlnt "sport = :$port") ]]; then
    echo "port or container in use" >&2; exit 2
fi
for d in ${devs//,/ }; do
    lock="$locks/npu_$d"
    mkdir "$lock" || exit 2
    printf 'task_id=%s\ncontainer=%s\ntimestamp=%s\n' "$task" "$name" "$(date -Is)" >"$lock/owner"
    taken+=("$lock")
    args+=(--device "/dev/davinci$d")
done
state=$(npu-smi info)
for d in ${devs//,/ }; do
    grep -q "No running processes found in NPU $d " <<<"$state" || { echo "device $d busy" >&2; exit 2; }
done
if [[ -n $media ]]; then
    media=$(realpath "$media")
    args+=(-v "$media:$media:ro" -e MEDIA_ROOT="$media")
fi
[[ $# -gt 0 ]] || set -- python3 -u -m engine --port "$port" ${media:+--media-root "$media"}
echo "t0 $(date +%s.%N) $name $devs $cpus $port"
docker run --rm --name "$name" --network host --cpuset-cpus "$cpus" --shm-size=2g \
    "${args[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro -v "$model:/model:ro" -v "$src:/engine:ro" -v "$cache:/cache" \
    -w /engine -e RAYON_NUM_THREADS=12 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e HOME=/cache/home -e TMPDIR=/cache/tmp -e ASCEND_CACHE_PATH=/cache/ascend \
    -e HCCL_IF_IP=127.0.0.1 -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=256 \
    -e ASCEND_SLOG_PRINT_TO_STDOUT="${SLOG:-0}" \
    --entrypoint /bin/bash "$image" -c '
        set -eu
        export ASCEND_CUSTOM_OPP_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
        info=$(npu-smi info 2>&1) || { echo "$info" >&2; exit 2; }
        exec "$@"
    ' native "$@"
