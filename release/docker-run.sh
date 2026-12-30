#!/usr/bin/env bash
# Host launcher. Only the start action maps the four NPUs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
image=$(cat "$here/IMAGE")
data=${C17_DATA:-$HOME/.local/share/q38-c17}
die() { echo "C17: $*" >&2; exit 1; }
[[ $# == 1 ]] || die 'usage: bash docker-run.sh check|install|start'
case "$1" in check|install|start) ;; *) die 'expected check, install or start';; esac
[[ $data == /* && $data != / ]] || die 'C17_DATA must be an absolute directory'
[[ -d /usr/local/Ascend/driver ]] || die '未找到 Ascend 驱动'
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
[[ $(docker image inspect "$image" --format '{{.Os}}/{{.Architecture}} {{.Id}}') == 'linux/arm64 sha256:fe8a930ba58a2ae5ffecbca33a3d8dff99257168fc4280fee01cfea604898bf0' ]] ||
    die '镜像不匹配'
mkdir -p "$data"
data=$(realpath "$data")
args=(--rm --entrypoint /bin/bash -v "$here:/release:ro" -v "$data:/opt/q38-c17"
      -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro)
if [[ $1 != start ]]; then
    opt=()
    if [[ $1 == check ]]; then opt+=(--check); fi
    exec docker run "${args[@]}" --network none "$image" /release/install.sh "${opt[@]}"
fi
[[ -d $data/app ]] || die '先运行 bash docker-run.sh install'
command -v ss >/dev/null || die "宿主机缺少 ss，请先安装 iproute2"
args+=(-v "$data/app/candidates/17_guarded_state:/engine:ro")
weights=$(realpath "${WEIGHTS_ROOT:-/home/models}")
[[ -d $weights && $weights != / ]] || die 'WEIGHTS_ROOT 应为权重父目录'
port=${PORT:-19094}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port<=65535)) || die 'invalid PORT'
task=${C17_TASK_ID:-qwen38_27b_c17}
[[ $task =~ ^[a-zA-Z0-9_-]+$ ]] || die 'invalid C17_TASK_ID'
name=s4_${task}_native_4
[[ -z $(ss -Hlnt "sport = :$port") ]] || die "端口 $port 已占用"
if docker inspect "$name" >/dev/null 2>&1; then die "容器 $name 已存在"; fi
mkdir -p /tmp/s4_locks
taken=()
cleanup() {
    if docker inspect "$name" >/dev/null 2>&1; then return; fi
    for lock in "${taken[@]}"; do
        if grep -qx "container=$name" "$lock/owner"; then
            rm -- "$lock/owner"
            rmdir "$lock"
        fi
    done
}
trap cleanup EXIT
for n in 4 5 6 7; do
    lock=/tmp/s4_locks/npu_$n
    mkdir "$lock" || die "卡 $n 已有锁"
    printf 'task_id=%s\ncontainer=%s\ntimestamp=%s\n' "$task" "$name" "$(date -Is)" >"$lock/owner"
    taken+=("$lock")
    args+=(--device "/dev/davinci$n")
done
info=$(npu-smi info)
for n in 4 5 6 7; do
    grep -q "No running processes found in NPU $n " <<<"$info" || die "卡 $n 未确认空闲"
done
if [[ -n ${MEDIA_ROOT:-} ]]; then
    media=$(realpath "$MEDIA_ROOT")
    [[ -d $media && $media != / ]] || die 'invalid MEDIA_ROOT'
    args+=(-v "$media:$media:ro" -e MEDIA_ROOT="$media")
fi
if [[ -n ${C17_TENANT_KEYS:-} ]]; then
    keys=$(realpath "$C17_TENANT_KEYS")
    [[ -s $keys && -f $keys ]] || die 'C17_TENANT_KEYS must name a nonempty file'
    args+=(-v "$keys:/run/secrets/c17-tenants.json:ro" -e C17_TENANT_KEYS=/run/secrets/c17-tenants.json)
fi
args+=(-e C17_SINGLE_TENANT="${C17_SINGLE_TENANT:-0}" -e C17_MAX_INFLIGHT="${C17_MAX_INFLIGHT:-64}"
       -e C17_QUEUE_TIMEOUT="${C17_QUEUE_TIMEOUT:-60}" -e C17_HEALTH_TIMEOUT="${C17_HEALTH_TIMEOUT:-10}")
echo "权重父目录 $weights，容器内同路径可见"
docker run -i "${args[@]}" --name "$name" --network host --shm-size=2g --cpuset-cpus="${C17_CPUS:-0-127}" \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v "$weights:$weights:ro" -e MODEL_DIR="${MODEL_DIR:-}" -e PORT="$port" -e C17_PAGES="${C17_PAGES:-}" \
    "$image" /release/start-service.sh
