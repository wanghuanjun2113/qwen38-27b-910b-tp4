#!/usr/bin/env bash
# Assemble an isolated C17 installation using the operator installer, without mapping NPUs.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
data=${C17_DATA:?Set C17_DATA to a dedicated absolute path}
[[ $# -le 1 && $data == /* && $data != / ]] || { echo 'Usage: C17_DATA=/data/q38 bash operators/install.sh [path/to/package.run]' >&2; exit 2; }
pkg=$(realpath "${1:-$repo/operators/qwen38-c17-ops-910b4-aarch64.run}")
test -f "$pkg" && test -f "$pkg.sha256" || { echo 'Need a .run file and its .sha256' >&2; exit 1; }
read -r expected _ <"$pkg.sha256"
[[ $expected =~ ^[0-9a-f]{64}$ && $(sha256sum "$pkg" | cut -d' ' -f1) == "$expected" ]] ||
    { echo 'Operator installer SHA256 mismatch' >&2; exit 1; }
mkdir -p "$data"
data=$(realpath "$data")
[[ $data != / && $data != "$repo" ]] || { echo 'Choose a separate data directory' >&2; exit 1; }
image=$(cat "$repo/release/IMAGE")
docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$repo:/repo:ro" -v "$pkg:/operators.run:ro" -v "$data:/opt/q38-c17" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --entrypoint /bin/bash "$image" -ec '
    bash /operators.run --install-path=/opt/q38-c17 --with-c17=/repo
    bash /operators.run --verify --install-path=/opt/q38-c17
    '
echo "Ready in $data. Start with the same C17_DATA using bash release/docker-run.sh start."
