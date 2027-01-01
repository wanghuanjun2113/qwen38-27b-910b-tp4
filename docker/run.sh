# Sourced from start.sh after argument and image validation.
command -v ss >/dev/null || die "需要 iproute2"
[[ -z $(ss -Hlnt "sport = :$PORT") ]] || die "端口 $PORT 已占用"
if docker inspect "$name" >/dev/null 2>&1;then die "$name 已存在";fi
exec 8>"$data/install.lock"
flock -n 8 || die "安装目录正在使用"
args=(--rm --network host --name "$name" --label "qweninfer.data=$data"
      --cpuset-cpus "${QWENINFER_CPUS:-$cpus}" --shm-size=2g
      -v "$data:/data" -v "$data/app:/engine:ro" -v "$root/scripts:/scripts:ro"
      -v "$model:/model:ro" -v "$driver:$driver:ro"
      -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro
      -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /etc/hccn.conf:/etc/hccn.conf:ro
      -e QWENINFER_HOME=/data -e MODEL_DIR="$model" -e PORT="$PORT" -e PAGES="$PAGES"
      -e WIDTH="$WIDTH" -e CHUNK="$CHUNK" -e PREFIX_CHECKPOINTS="$PREFIX_CHECKPOINTS" -e EAGER="$EAGER"
      -e ENABLE_THINKING="$ENABLE_THINKING" -e API_PREFIX="$API_PREFIX"
      -e MAX_INFLIGHT="$MAX_INFLIGHT" -e HEALTH_TIMEOUT="$HEALTH_TIMEOUT"
      -e WRITE_TIMEOUT="$WRITE_TIMEOUT" -e MAX_PENDING_CHUNKS="$MAX_PENDING_CHUNKS"
      -e QUEUE_TIMEOUT="$QUEUE_TIMEOUT" -e SINGLE_TENANT="$SINGLE_TENANT"
      --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
if [[ -n ${TENANT_KEYS:-} ]]; then
    args+=(-v "$(realpath "$TENANT_KEYS"):/run/secrets/tenants.json:ro" -e TENANT_KEYS=/run/secrets/tenants.json)
fi
if [[ -n ${MEDIA_ROOT:-} ]];then
    media=$(realpath "$MEDIA_ROOT")
    [[ -d $media && $media != / ]] || die "无效的媒体目录"
    args+=(-v "$media:$media:ro" -e MEDIA_ROOT="$media")
fi
mkdir -p /tmp/s4_locks
taken=()
ssd_mount=
cleanup() {
    if docker inspect "$name" >/dev/null 2>&1;then return;fi
    if [[ -n $ssd_mount ]]; then rmdir -- "$ssd_mount" || :; fi
    for lock in "${taken[@]}";do
        if grep -Fqx "container=$name" "$lock/owner";then
            rm -- "$lock/owner"; rmdir "$lock"
        fi
    done
}
trap cleanup EXIT
IFS=, read -ra cards <<<"$DEVICES"
for n in "${cards[@]}"; do
    lock=/tmp/s4_locks/npu_$n
    mkdir "$lock" || die "卡 $n 已有锁"
    taken+=("$lock")
    printf 'task_id=%s\ncontainer=%s\ntimestamp=%s\n' "${QWENINFER_TASK_ID:-qweninfer}" "$name" "$(date -Is)" >"$lock/owner"
    args+=(--device "/dev/davinci$n")
done
info=$(npu-smi info)
for n in "${cards[@]}";do
    grep -q "No running processes found in NPU $n " <<<"$info" || die "卡 $n 未确认空闲"
done
if [[ $SSD_MIB != 0 ]]; then
    parent=$(python3 -IB "$root/qweninfer/cache/resources.py" "${SSD_DIR:-}" "$data")
    if [[ -z $parent ]]; then
        [[ $SSD_MIB == auto ]] || die "未找到可写 SSD，请指定 --ssd-dir"
        echo "未找到可写的本地 SSD，跳过 SSD 层" >&2
        SSD_MIB=0
    else
        [[ $parent == /* && $parent != *:* ]] || die "无效的 SSD 挂载点"
        ssd_mount=$(mktemp -d "$parent/.qweninfer-kv.XXXXXXXX")
        args+=(-v "$ssd_mount:/kv-ssd" -e SSD_DIR=/kv-ssd)
        echo "SSD 缓存目录 $ssd_mount"
    fi
fi
args+=(-e DRAM_MIB="$DRAM_MIB" -e SSD_MIB="$SSD_MIB")
echo "实例 $name · TP4 $DEVICES · 端口 $PORT · KV 页 $PAGES"
echo "$access · 前缀检查点 $PREFIX_CHECKPOINTS · 验证宽度 $WIDTH · 预填充块 $CHUNK · EAGER=$EAGER · ENABLE_THINKING=$ENABLE_THINKING"
docker run "${args[@]}" -w /engine --entrypoint /bin/bash "$image" /scripts/serve.sh
