#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help ]];then echo "Usage: ./stop.sh";exit 0;fi
source "$(dirname "$0")/docker/common.sh"
docker info >/dev/null
if ! docker inspect "$name" >/dev/null 2>&1; then echo "此实例未运行";exit 0;fi
owner=$(docker inspect -f '{{index .Config.Labels "qweninfer.data"}}' "$name")
[[ $owner == "$data" ]] || die "容器归属不一致"
docker stop -t 30 "$name"
