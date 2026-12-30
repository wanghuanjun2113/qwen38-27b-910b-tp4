#!/usr/bin/env bash
# Inside the container. The state directory must outlive the container.
set -euo pipefail
umask 077
root=${C17_HOME:-/opt/q38-c17}
state=$root/state
app=$root/app
src=$app/candidates/17_guarded_state
port=${PORT:-19094}
fail() { echo "C17: $*" >&2; exit 1; }
[[ $root == /* && -f $src/build/plan.so ]] || fail '请先运行 install.sh'
pages=${C17_PAGES:-6849}
if [[ $# == 2 && $1 == --pages ]]; then pages=$2
elif [[ $# != 0 ]]; then fail 'usage: bash start-service.sh [--pages N]'; fi
[[ $pages =~ ^[1-9][0-9]{3,4}$ ]] && ((pages >= 1025)) || fail 'pages must be at least 1025'
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port<=65535)) || fail 'invalid PORT'
tenant=()
case "${C17_SINGLE_TENANT:-0}" in
  0) ;;
  1) tenant+=(--single-tenant);;
  *) fail 'C17_SINGLE_TENANT must be 0 or 1';;
esac
if [[ -n ${C17_TENANT_KEYS:-} ]]; then
    [[ ${#tenant[@]} == 0 && $C17_TENANT_KEYS == /* && -f $C17_TENANT_KEYS ]] ||
        fail '请选择一种隔离模式，租户文件要求容器内绝对路径'
    tenant+=(--tenant-keys "$C17_TENANT_KEYS")
fi
mkdir -p "$state"
exec 9>"$state/service.lock"
flock -n 9 || fail '此安装已有启动或运行中的服务'
config=$state/model-dir
model=${MODEL_DIR:-}
if [[ -z $model && -s $config ]]; then
    IFS= read -r model <"$config"
    echo "使用已保存的权重目录 $model"
fi
if [[ -z $model ]]; then
    printf '请输入容器内可见的 Qwen3.8-27B-W8A8 权重目录（绝对路径）: ' >&2
    IFS= read -r model || fail '未输入路径。非交互时请设置 MODEL_DIR'
fi
[[ $model == /* && -d $model && $model != *$'\n'* ]] || fail '目录不可用。可用 MODEL_DIR=/绝对路径 重新指定'
model=$(realpath "$model")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=12
export LD_LIBRARY_PATH="$src/native/catlass:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
export HCCL_IF_IP=127.0.0.1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export HOME=$state/home TMPDIR=$state/tmp ASCEND_CACHE_PATH=$state/ascend XDG_CACHE_HOME=$state/home
mkdir -p "$HOME" "$TMPDIR" "$ASCEND_CACHE_PATH"
cd "$src"
key=$(python3 -B - "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
from tools.pack import FILES
root = Path(sys.argv[1])
fingerprint = hashlib.sha256(b"c17-abi57:" + str(root).encode())
for name, digest in FILES.items():
    path = root / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"权重元数据不匹配 {name}，请确认动态 INT8 版本或设置 MODEL_DIR")
index = json.loads((root / "quant_model_weights.safetensors.index.json").read_bytes())
for name in sorted(set(index["weight_map"].values())):
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"缺少权重分片 {name}")
    s = path.stat()
    fingerprint.update(f"{name}:{s.st_size}:{s.st_mtime_ns}\n".encode())
print(fingerprint.hexdigest())
PY
)
cache=$state/$key
if [[ ! -d $cache ]]; then
    echo "首次准备权重分片"
    tmp=$(mktemp -d "$state/.pack.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    python3 -B tools/pack_vision.py "$model" "$tmp/vision" & vision=$!
    python3 -B tools/pack.py "$model" "$tmp/images" || { wait "$vision" || :; exit 1; }
    wait "$vision"
    python3 -B tools/draft_pack.py "$tmp/images" "$tmp/draft"
    python3 -B tools/coefficients.py "$model" "$tmp/coefficients"
    # The native loader opens obj/../draft. A symlink here would change its parent.
    cp -a "$app/cache/17_guarded_state/obj" "$tmp/obj"
    mv -T "$tmp" "$cache"
    trap - EXIT
else
    echo "复用已有分片"
fi
[[ ! -L $cache/obj ]] || fail "缓存中的 obj 必须为真实目录"
for item in images/manifest.json vision/position.npy draft/3.idx coefficients/3.idx obj/index; do
    [[ -s $cache/$item ]] || fail "不完整的缓存 $cache/$item"
done
printf '%s\n' "$model" >"$state/.model-dir.$$"
mv -f "$state/.model-dir.$$" "$config"
args=(--model "$model" --cache "$cache" --port "$port" --pages "$pages" "${tenant[@]}"
      --max-inflight "${C17_MAX_INFLIGHT:-64}" --queue-timeout "${C17_QUEUE_TIMEOUT:-60}"
      --health-timeout "${C17_HEALTH_TIMEOUT:-10}")
if [[ -n ${MEDIA_ROOT:-} ]]; then args+=(--media-root "$MEDIA_ROOT"); fi
echo "启动 C17，API http://127.0.0.1:$port，模型别名 qwen3.6，KV 页 $pages"
sha256sum build/core.so build/plan.so
exec python3 -Bu -m engine "${args[@]}"
