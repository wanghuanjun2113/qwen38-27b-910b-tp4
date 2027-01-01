#!/usr/bin/env bash
set -euo pipefail
umask 077
fail() { echo "$*" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=12
export LD_LIBRARY_PATH="/data/ops/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
export HCCL_IF_IP=127.0.0.1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
export HOME=/data/cache/home TMPDIR=/data/cache/tmp ASCEND_CACHE_PATH=/data/cache/ascend XDG_CACHE_HOME=/data/cache/home
mkdir -p "$HOME" "$TMPDIR" "$ASCEND_CACHE_PATH" /data/{config,weights}
model=/model
source /scripts/prepare_weights.sh
printf '%s\n' "$MODEL_DIR" >/data/config/.model-dir.tmp
mv -f /data/config/.model-dir.tmp /data/config/model-dir
args=(--model "$model" --cache "$cache" --port "$PORT" --api-prefix "$API_PREFIX" --pages "$PAGES"
      --width "$WIDTH" --chunk "$CHUNK" --prefix-checkpoints "$PREFIX_CHECKPOINTS"
      --dram-mib "$DRAM_MIB" --ssd-mib "$SSD_MIB"
      --write-timeout "$WRITE_TIMEOUT" --max-pending-chunks "$MAX_PENDING_CHUNKS"
      --queue-timeout "$QUEUE_TIMEOUT" --max-inflight "$MAX_INFLIGHT" --health-timeout "$HEALTH_TIMEOUT")
if [[ $SSD_MIB != 0 ]];then args+=(--ssd-dir "$SSD_DIR");fi
if [[ $EAGER == 1 ]];then args+=(--eager);fi
if [[ $ENABLE_THINKING == 1 ]]; then
    args+=(--enable-thinking)
else
    args+=(--no-enable-thinking)
fi
if [[ $SINGLE_TENANT == 1 ]];then args+=(--single-tenant);fi
if [[ -n ${TENANT_KEYS:-} ]];then args+=(--tenant-keys "$TENANT_KEYS");fi
if [[ -n ${MEDIA_ROOT:-} ]];then args+=(--media-root "$MEDIA_ROOT");fi
echo "QwenInfer $(cat VERSION) · http://127.0.0.1:$PORT${API_PREFIX:-/v1} · API 模型名 qwen3.6"
exec python3 -Bu -m qweninfer "${args[@]}"
