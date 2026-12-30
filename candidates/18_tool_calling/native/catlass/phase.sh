#!/bin/bash
set -eu
cd "$(dirname "$0")"
a=$ASCEND_HOME_PATH
bisheng -xasc -fPIC -shared -O3 -std=gnu++17 --npu-arch=dav-2201 -DCATLASS_ARCH=2201 \
        -I"$a"/include -I"$a"/pkg_inc -I"$a"/pkg_inc/runtime \
        -I"$a"/asc/include -I"$a"/asc/include/adv_api -I"$a"/asc/include/impl -I"$a"/asc/include/interface \
        -I"$a"/tools/tikcpp/tikcfw -I"$a"/tools/tikcpp/tikcfw/impl -I"$a"/tools/tikcpp/tikcfw/interface \
        -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
        -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-dcci-insert-for-scalar=false \
        -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value -Wno-unused-command-line-argument \
        rendezvous.cpp -L"$a"/lib64 -lascendcl -lruntime -lc_sec -o rendezvous.new.so
mv rendezvous.new.so rendezvous.so
sha256sum rendezvous.so
