#!/usr/bin/env bash
# Run inside the pinned ARM64 image. No Git worktree or NPU is needed.
set -euo pipefail
umask 022
here=$(cd "$(dirname "$0")" && pwd -P)
root=${C18_HOME:-/opt/q38-c18}
archive=qwen38-910b4-tp4-18_tool_calling.tar.gz
fail() { echo "C18: $*" >&2; exit 1; }
check=0
previous=
if [[ ${1:-} == --check ]]; then check=1; shift; fi
if [[ $# == 2 && $1 == --from-c17 ]]; then
    [[ $2 == /* && -f $2/candidates/17_guarded_state/SHA256SUMS ]] || fail '需要 C17 的绝对 app 路径'
    previous=$(realpath "$2")
    [[ ! -e $previous/.git && ! -L $previous/.git ]] || fail '请使用已安装的 C17 app 目录'
elif [[ $# != 0 ]]; then
    fail 'usage: bash install.sh [--check] [--from-c17 /opt/q38-c17/app]'
fi
[[ $root == /* && $root != / ]] || fail 'C18_HOME must be an absolute directory'
[[ $(uname -m) == aarch64 && $(readlink -f /usr/local/Ascend/cann) == /usr/local/Ascend/cann-9.3.0.P253 ]] ||
    fail '请使用 IMAGE 指定的 ARM64 镜像并只读挂载 Ascend 驱动'
export PYTHONDONTWRITEBYTECODE=1
python3 - <<'PY'
from importlib.metadata import version
import sys
if sys.version_info[:3] != (3, 12, 13):
    raise SystemExit("C18 requires the pinned Python 3.12.13 environment")
for key, expected in {"jsonschema":"4.26.0", "vllm-ascend":"0.35.0rc1", "flash-linear-attention-npu-a2":"26.11.0.dev20261210+f7a61ae", "torch":"2.13.0+cpu", "tokenizers":"0.23.3"}.items():
    if version(key) != expected:
        raise SystemExit(f"{key} expected {expected}, found {version(key)}")
import jsonschema, aiohttp, jinja2, numpy, PIL
PY
verify_tree() (
    cd "$1"
    echo '7a6d917f8ded04fd75c236eb985dba84636463e07f6c6b868fec39ea3e8429af  CHECKSUMS
769658051d070705f61321133f8c76cbea2f68c44ecf9ea66e2b2818822e77e9  README.md' | sha256sum -c --quiet -
    sha256sum -c --quiet CHECKSUMS
    cd candidates/18_tool_calling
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
    echo '15cfb53ef6561773b4a25c50d49a7d20e103b218e5060500b3945bbbef117aa7  C17-to-C18.patch' | sha256sum -c -
else
    echo "d1946989681eccd167b59e5e1b4ee91cba9704817b1baf9ed4de7c8f2f9432db  $archive" | sha256sum -c -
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
tree="$temp/qwen38_tp4_18_tool_calling"
if [[ -n $previous ]]; then
    # Keep the old installation and its runtime state untouched.
    cp -a --no-preserve=ownership "$previous" "$tree"
    (
        git init -q "$temp/index"
        export GIT_DIR="$temp/index/.git" GIT_WORK_TREE="$tree"
        cd "$tree"
        git add -f -- .
        [[ $(git write-tree) == 874b10f398613b46efe9aff406807f7173ae01b5 ]] || fail 'C17 安装树与发布版不一致'
        git apply --index --whitespace=nowarn "$here/C17-to-C18.patch"
        [[ $(git write-tree) == b6af0a7fc0332faf861949e0d6aa290a065f9d25 ]] || fail 'C18 目标树校验失败'
    )
else
    tar --no-same-owner -xzf "$archive" -C "$temp"
fi
verify_tree "$tree"
if ((check)); then echo "镜像与安装内容预检通过，未安装"; exit 0; fi
mv -nT -- "$tree" "$root/app"
[[ ! -e $tree ]] || fail 'another installation won the race; rerun --check'
echo "C18 安装成功 $root/app"
