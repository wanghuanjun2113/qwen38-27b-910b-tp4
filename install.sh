#!/usr/bin/env bash
# Linux ARM64 Docker host. Does not require weights or NPU access.
set -euo pipefail
usage() {
    echo "Usage: ./install.sh [--check] [--offline ABI_ARCHIVE_OR_DIRECTORY | --build-from-source]"
}
mode=prebuilt; check=0; offline=0
while (( $# )); do
    case "$1" in
      --check) check=1;;
      --offline)
        [[ $# -ge 2 && -n ${2:-} && $mode == prebuilt && $offline == 0 ]] || { usage; exit 2; }
        offline=1;shift; file=$1
        if [[ -d $file ]]; then file=$file/qweninfer-abi57-910b4-aarch64.tar.gz; fi
        export QWENINFER_ARCHIVE="$file";;
      --build-from-source) [[ $offline == 0 ]] || { usage; exit 2; };mode=source;;
      --help|-h) usage;exit 0;;
      *) usage;exit 2;;
    esac
    shift
done
source "$(dirname "$0")/docker/common.sh"
check_image
mkdir -p "$data"
exec 8>"$data/install.lock"
flock -n 8 || die "安装目录正在使用"
if docker inspect "$name" >/dev/null 2>&1; then die "请先停止本实例"; fi
fingerprint() { python3 -B "$root/scripts/artifacts.py" fingerprint "$1"; }
if [[ $mode == prebuilt ]]; then
    archive=$(python3 -B "$root/scripts/artifacts.py" fetch)
    export QWENINFER_ARCHIVE="$archive"
    if (( !check )) && [[ -f $data/.install-id && ! -L $data/.install-id ]]; then
        if current=$(fingerprint "$data") && [[ $current == "$(cat "$data/.install-id")" ]]; then
            echo "已核对安装输入和应用、运行库、算子，复用 $data"
            echo "启动命令 ./start.sh（默认单租户，仅限可信客户端）"
            exit 0
        fi
    fi
fi
tmp=$(mktemp -d "$data/.install.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
mkdir "$tmp/app"
cp -a "$root/qweninfer" "$root/VERSION" "$tmp/app/"
if [[ $mode == source ]]; then
    bash "$root/build_ops.sh" --from-source --output "$tmp/ops.run"
else
    python3 -B "$root/scripts/artifacts.py" stage "$archive" "$tmp"
    bash "$root/build_ops.sh" --output "$tmp/ops.run"
fi
docker run --rm --network none --name "$name-install" --entrypoint /bin/bash \
    --cpuset-cpus "${BUILD_CPUS:-96-107}" -v "$tmp:/data" -v "$root:/src:ro" \
    -v "$driver:$driver:ro" -w /data/app -e QWENINFER_HOME=/data \
    "$image" /src/scripts/check_env.sh "$mode" "$check"
if ((check)); then echo "预检通过，未安装";exit 0;fi
if [[ $mode == prebuilt ]]; then fingerprint "$tmp" >"$tmp/.install-id"; fi
for part in app lib ops; do
    if [[ -e $data/$part || -L $data/$part ]];then
        [[ -d $data/$part && ! -L $data/$part ]] && diff -qr --no-dereference "$data/$part" "$tmp/$part" >/dev/null ||
            die "$data/$part 与本次安装内容不同，请使用新的 QWENINFER_HOME"
    fi
done
for part in app lib ops; do
    if [[ ! -d $data/$part ]];then mv "$tmp/$part" "$data/$part";fi
done
if [[ $mode == prebuilt ]]; then mv -T "$tmp/.install-id" "$data/.install-id"; fi
echo "QwenInfer $(cat "$data/app/VERSION") 已安装到 $data"
echo "启动命令 ./start.sh（默认单租户，仅限可信客户端）"
