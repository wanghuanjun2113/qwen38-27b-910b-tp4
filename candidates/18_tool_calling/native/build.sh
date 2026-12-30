#!/bin/bash
set -eu
cd "$(dirname "$0")"
fla=$(python3 -c "import sysconfig;print(sysconfig.get_path('purelib'))")/fla_npu/opp/vendors/fla_npu_transformer/op_api
mkdir -p ../build
if [[ "$1" == resize.so ]]; then
    cpu=$(python3 -c "import sysconfig;print(sysconfig.get_path('purelib'))")/torch
    g++ -std=c++20 -O2 -fPIC -shared resize.cpp -I"$cpu/include" -L"$cpu/lib" \
        -Wl,-z,defs,-rpath,"$cpu/lib" -ltorch_cpu -lc10 -o ../build/resize.so.tmp
    mv ../build/resize.so.tmp ../build/resize.so
    exit 0
fi
g++ -std=c++17 -fopenmp -O3 -fPIC -Wall -Wextra -Wno-deprecated-declarations -I"$ASCEND_HOME_PATH/include" \
  -I"$ASCEND_HOME_PATH/include/aclnnop" -I"$fla/include" -I"$fla/include/aclnnop" -Wl,-z,defs,-Bsymbolic-functions -L"$ASCEND_HOME_PATH/lib64" \
  -L"$fla/lib" -Wl,-rpath,"$fla/lib" \
  -o "../build/$1.tmp" "${@:2}" -Wl,--no-as-needed -lcust_opapi -lopapi -lnnopbase -lhccl -lascendcl -ldl -pthread
mv "../build/$1.tmp" "../build/$1"
