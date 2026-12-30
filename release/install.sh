#!/usr/bin/env bash
# Run inside the pinned ARM64 image. No Git worktree or NPU is needed.
set -euo pipefail
umask 022
here=$(cd "$(dirname "$0")" && pwd -P)
root=${C17_HOME:-/opt/q38-c17}
archive=qwen38-910b4-tp4-17_guarded_state.tar.gz
fail() { echo "C17: $*" >&2; exit 1; }
check=0
previous=
if [[ ${1:-} == --check ]]; then check=1; shift; fi
if [[ $# == 2 && $1 == --from-c13 ]]; then
    [[ $2 == /* && -f $2/candidates/13_sampling_graphs/SHA256SUMS ]] || fail '需要 C13 的绝对 app 路径'
    previous=$(realpath "$2")
    [[ ! -e $previous/.git && ! -L $previous/.git ]] || fail '请使用已安装的 C13 app 目录'
elif [[ $# != 0 ]]; then
    fail 'usage: bash install.sh [--check] [--from-c13 /opt/q38-c13/app]'
fi
[[ $root == /* && $root != / ]] || fail 'C17_HOME must be an absolute directory'
[[ $(uname -m) == aarch64 && $(readlink -f /usr/local/Ascend/cann) == /usr/local/Ascend/cann-9.3.0.P253 ]] ||
    fail '请使用 IMAGE 指定的 ARM64 镜像并只读挂载 Ascend 驱动'
export PYTHONDONTWRITEBYTECODE=1
python3 - <<'PY'
from importlib.metadata import version
import sys
if sys.version_info[:3] != (3, 12, 13):
    raise SystemExit("C17 requires the pinned Python 3.12.13 environment")
for key, expected in {"vllm-ascend":"0.35.0rc1", "flash-linear-attention-npu-a2":"26.11.0.dev20261210+f7a61ae", "torch":"2.13.0+cpu", "tokenizers":"0.23.3"}.items():
    if version(key) != expected:
        raise SystemExit(f"{key} expected {expected}, found {version(key)}")
import aiohttp, jinja2, numpy, PIL
PY
verify_tree() (
    cd "$1"
    echo 'b57cde63a86a15d685e3a2d35d575dbfcde117ea563904e1b305e4dfb0d0baff  CHECKSUMS
013f3065e1ba2f1cb3b68690b06b136729951edbd3d059f1988029079cf85ac9  README.md' | sha256sum -c --quiet -
    sha256sum -c --quiet CHECKSUMS
    cd candidates/17_guarded_state
    sha256sum --quiet -c SHA256SUMS
    export LD_LIBRARY_PATH="$PWD/native/catlass:${LD_LIBRARY_PATH:-}"
    for lib in build/*.so native/catlass/*.so; do
        deps=$(ldd "$lib")
        if grep -q 'not found' <<<"$deps"; then echo "$deps" >&2; fail "$lib 缺少动态库"; fi
    done
    python3 -B -m engine --help >/dev/null
)
cd "$here"
if [[ -n $previous ]]; then
    echo 'dd6714eeb7a5ddcf2262921961f3258855d69600165125a623e638015b557fa1  C13-to-C17.patch' | sha256sum -c -
else
    echo "1086a00ec1ce98610e54d40c4d50e052d47185b9b9bec9a1ef4f299a95e45f5b  $archive" | sha256sum -c -
    sha256sum --quiet -c "$archive.sha256"
fi
if [[ -e $root/app || -L $root/app ]]; then
    [[ -d $root/app && ! -L $root/app ]] || fail "invalid app path"
    verify_tree "$root/app"
    echo "原安装校验通过，保留现有分片和设置 $root/app"
    exit 0
fi
if ((check)); then
    temp=$(mktemp -d)
else
    mkdir -p "$root"
    temp=$(mktemp -d "$root/.install.XXXXXXXX")
fi
trap 'rm -rf -- "$temp"' EXIT
tree="$temp/qwen38_tp4_17_guarded_state"
if [[ -n $previous ]]; then
    # Keep the old installation and its runtime state untouched.
    cp -a --no-preserve=ownership "$previous" "$tree"
    (
        git init -q "$temp/index"
        export GIT_DIR="$temp/index/.git" GIT_WORK_TREE="$tree"
        cd "$tree"
        git add -f -- .
        [[ $(git write-tree) == 435697684d58c1a92ad95675fed96e28aecb1418 ]] || fail 'C13 安装树与发布版不一致'
        git apply --index --whitespace=nowarn "$here/C13-to-C17.patch"
        [[ $(git write-tree) == 874b10f398613b46efe9aff406807f7173ae01b5 ]] || fail 'C17 目标树校验失败'
    )
else
    tar --no-same-owner -xzf "$archive" -C "$temp"
fi
verify_tree "$tree"
if ((check)); then echo "镜像与安装内容预检通过，未安装"; exit 0; fi
mv -nT -- "$tree" "$root/app"
[[ ! -e $tree ]] || fail 'another installation won the race; rerun --check'
echo "C17 安装成功 $root/app"
