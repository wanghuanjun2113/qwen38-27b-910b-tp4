# Sourced by serve.sh in the pinned image.
key=$(python3 -B - "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
from qweninfer.weights.pack import FILES
root = Path(sys.argv[1])
fingerprint = hashlib.sha256(b"qweninfer-abi57:" + str(root).encode())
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
cache=/data/weights/$key
if [[ ! -d $cache ]]; then
    echo "首次准备权重分片"
    tmp=$(mktemp -d "/data/weights/.pack.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    # Both auxiliary packs read the original weights, independently of the TP images.
    (
        python3 -B -m qweninfer.weights.pack_vision "$model" "$tmp/vision"
        python3 -B -m qweninfer.weights.coefficients "$model" "$tmp/coefficients"
    ) &
    auxiliary=$!
    python3 -B -m qweninfer.weights.pack "$model" "$tmp/images" || { wait "$auxiliary" || :; exit 1; }
    wait "$auxiliary"
    python3 -B -m qweninfer.weights.draft_pack "$tmp/images" "$tmp/draft"
    # The native loader opens obj/../draft. A symlink here would change its parent.
    cp -a "/data/ops/obj" "$tmp/obj"
    mv -T "$tmp" "$cache"
    trap - EXIT
else
    echo "复用已有分片"
fi
[[ ! -L $cache/obj ]] || fail "缓存中的 obj 必须为真实目录"
for item in images/manifest.json vision/position.npy draft/3.idx coefficients/3.idx obj/index; do
    [[ -s $cache/$item ]] || fail "不完整的缓存 $cache/$item"
done
