# Shared paths for the three host entry points.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
die() { echo "QwenInfer: $*" >&2; exit 1; }
data=${QWENINFER_HOME:-$HOME/.local/share/qweninfer}
[[ $data == /* && $data != / && $data != *:* ]] || die "QWENINFER_HOME must be an absolute data directory"
data=$(realpath -m "$data")
[[ $data != / && $data != "$root" ]] || die "Use a separate data directory"
image=$(cat "$root/docker/IMAGE")
name=qweninfer-$(printf '%s' "$data" | sha256sum | cut -c1-12)
driver=/usr/local/Ascend/driver
check_image() {
    [[ -d $driver ]] || die "未找到 Ascend 驱动"
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        [[ ${offline:-0} == 0 ]] || die "请先在宿主机加载 docker/IMAGE 指定的镜像"
        docker pull "$image"
    fi
    [[ $(docker image inspect "$image" --format '{{.Os}}/{{.Architecture}} {{.Id}}') == 'linux/arm64 sha256:fe8a930ba58a2ae5ffecbca33a3d8dff99257168fc4280fee01cfea604898bf0' ]] || die "镜像版本不匹配"
}
