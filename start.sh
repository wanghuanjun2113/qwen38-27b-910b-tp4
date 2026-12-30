#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: ./start.sh [--model /absolute/path] [--devices 4,5,6,7] [--port N] [--pages N] [--single-tenant | --tenant-keys FILE]"
}
if [[ ${1:-} == --help || ${1:-} == -h ]];then usage;exit 0;fi
source "$(dirname "$0")/docker/common.sh"
source "$root/configs/default.env"
while (( $# )); do
    case "$1" in
        --model) MODEL_DIR=${2:?missing model};shift;;
        --port) PORT=${2:?missing port};shift;;
        --devices) DEVICES=${2:?missing devices};shift;;
        --pages) PAGES=${2:?missing pages};shift;;
        --single-tenant) SINGLE_TENANT=1;;
        --tenant-keys) TENANT_KEYS=${2:?missing file};shift;;
        *) usage; exit 2;;
    esac
    shift
done
[[ -s $data/lib/plan.so && -s $data/app/VERSION && -s $data/ops/obj/index ]] || die "请先运行 ./install.sh"
[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && ((PORT<=65535)) || die "invalid port"
[[ $PAGES =~ ^[1-9][0-9]{3,4}$ ]] && ((PAGES>=1025)) || die "invalid pages"
case "$DEVICES" in
    4,5,6,7) cpus=0-127;;
    0,1,2,3) cpus=128-255;;
    *) die "请选择同一 NUMA 组的四张卡 4,5,6,7 或 0,1,2,3";;
esac
[[ $SINGLE_TENANT == 0 || $SINGLE_TENANT == 1 ]] || die "invalid SINGLE_TENANT"
[[ $SINGLE_TENANT == 0 || -z ${TENANT_KEYS:-} ]] || die "单租户与密钥模式互斥"
check_image
model=${MODEL_DIR:-}
if [[ -z $model && -s $data/config/model-dir ]]; then
    IFS= read -r model <"$data/config/model-dir"
    echo "使用已保存的权重目录 $model"
fi
if [[ -z $model ]];then
    read -r -p "请输入 Qwen3.8-27B-W8A8 权重目录的绝对路径: " model || die "非交互启动请传 --model"
fi
[[ $model == /* && -d $model && $model != *:* && $model != *$'\n'* ]] || die "权重目录不可用"
model=$(realpath "$model")
[[ $model != / && -s $model/quant_model_weights.safetensors.index.json ]] || die "缺少 W8A8 权重索引"
source "$root/docker/run.sh"
