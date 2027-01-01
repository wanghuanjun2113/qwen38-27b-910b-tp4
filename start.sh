#!/usr/bin/env bash
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: ./start.sh [--model /absolute/path] [--devices 4,5,6,7] [--port N] [--api-prefix PATH]
                  [--single-tenant | --no-single-tenant | --tenant-keys FILE]
                  [--enable-thinking | --no-enable-thinking]
                  [--pages N] [--width N] [--chunk N] [--prefix-checkpoints N] [--eager]
                  [--dram-mib auto|N] [--ssd-mib auto|N] [--ssd-dir /absolute/path]
All routes use /rest/netrsn/v1/netrsn-qwenlarge by default. Set API_PREFIX
or pass --api-prefix PATH to override. Use --api-prefix '' for legacy paths.
Thinking is off by default. A request can override the server setting.
The TP4 prefix pool uses available DRAM on demand (default: auto, 70%).
SSD is off by default. Use --ssd-mib auto for 80% of the largest free SSD
or specify a size in MiB. Use --dram-mib 0 --ssd-mib 0 for HBM only.
Default: trusted single tenant, prefix sharing on, 6849 pages, 16 checkpoints,
         width 32, chunk 18432, graph replay with warm-up.
Use --tenant-keys for separate tenants or --no-single-tenant for anonymous isolation.
HELP
}
if [[ ${1:-} == --help || ${1:-} == -h ]];then usage;exit 0;fi
source "$(dirname "$0")/docker/common.sh"
source "$root/configs/default.env"
while (( $# )); do
    case "$1" in
        --model) MODEL_DIR=${2:?missing model};shift;;
        --port) PORT=${2:?missing port};shift;;
        --api-prefix) (( $# >= 2 )) || die "missing API prefix";export API_PREFIX="$2";shift;;
        --api-prefix=*) export API_PREFIX="${1#*=}";;
        --devices) DEVICES=${2:?missing devices};shift;;
        --pages) PAGES=${2:?missing pages};shift;;
        --width) WIDTH=${2:?missing width};shift;;
        --chunk) CHUNK=${2:?missing chunk};shift;;
        --prefix-checkpoints) PREFIX_CHECKPOINTS=${2:?missing checkpoints};shift;;
        --dram-mib) DRAM_MIB=${2:?missing DRAM budget};shift;;
        --ssd-mib) SSD_MIB=${2:?missing SSD budget};shift;;
        --ssd-dir) SSD_DIR=${2:?missing SSD directory};shift;;
        --eager) EAGER=1;;
        --enable-thinking) ENABLE_THINKING=1;;
        --no-enable-thinking) ENABLE_THINKING=0;;
        --single-tenant) SINGLE_TENANT=1;;
        --no-single-tenant) SINGLE_TENANT=0;;
        --tenant-keys) TENANT_KEYS=${2:?missing file};shift;;
        *) usage; exit 2;;
    esac
    shift
done
API_PREFIX=$(python3 -IB "$root/qweninfer/api/paths.py")
[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && ((PORT<=65535)) || die "invalid port"
[[ $PAGES =~ ^[1-9][0-9]{3,4}$ ]] && ((PAGES>=1025)) || die "invalid pages"
case "$DEVICES" in
    4,5,6,7) cpus=0-127;;
    0,1,2,3) cpus=128-255;;
    *) die "请选择同一 NUMA 组的四张卡 4,5,6,7 或 0,1,2,3";;
esac
case "$WIDTH" in
    [1-9]|10|12|14|16|20|24|28|32) ;;
    *) die "invalid width (1-10, 12, 14, 16, 20, 24, 28, 32)";;
esac
[[ $CHUNK =~ ^[1-9][0-9]{0,4}$ ]] && ((CHUNK<=18432)) || die "invalid chunk (1-18432)"
[[ $PREFIX_CHECKPOINTS =~ ^(0|[1-9][0-9]{0,2})$ ]] && ((PREFIX_CHECKPOINTS<=256)) || die "invalid prefix checkpoints (0-256)"
for budget in "$DRAM_MIB" "$SSD_MIB"; do
    [[ $budget =~ ^(auto|0|[1-9][0-9]{0,11})$ ]] || die "缓存容量必须是 auto 或非负整数 MiB"
done
if [[ -n ${SSD_DIR:-} ]]; then
    [[ $SSD_DIR == /* && $SSD_DIR != *:* && $SSD_DIR != *$'\n'* && $SSD_DIR != *$'\r'* ]] || die "无效的 SSD 目录"
fi
[[ $EAGER == 0 || $EAGER == 1 ]] || die "invalid EAGER"
[[ $ENABLE_THINKING == 0 || $ENABLE_THINKING == 1 ]] || die "ENABLE_THINKING must be 0 or 1"
[[ $SINGLE_TENANT == auto || $SINGLE_TENANT == 0 || $SINGLE_TENANT == 1 ]] || die "invalid SINGLE_TENANT"
if [[ ${TENANT_KEYS+x} ]];then
    [[ $SINGLE_TENANT != 1 ]] || die "单租户与密钥模式互斥"
    [[ -f $TENANT_KEYS && -s $TENANT_KEYS ]] || die "无效的租户文件"
    SINGLE_TENANT=0
    access="租户密钥隔离"
elif [[ $SINGLE_TENANT == 0 ]];then
    PREFIX_CHECKPOINTS=0
    access="匿名隔离，不跨请求复用"
else
    SINGLE_TENANT=1
    access="单租户，仅限可信客户端"
fi
if [[ $PREFIX_CHECKPOINTS == 0 ]]; then DRAM_MIB=0; SSD_MIB=0; fi
[[ -s $data/lib/core.so && -s $data/lib/plan.so && -s $data/app/VERSION && -s $data/ops/obj/index ]] || die "请先运行 ./install.sh"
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
