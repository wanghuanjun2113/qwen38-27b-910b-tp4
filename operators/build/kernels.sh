#!/bin/bash
# Offline. Build inside the same ARM64 image with CATLASS 4de8fe570a.
set -euo pipefail
cd "$(dirname "$0")"
headers=$(cd "${CATLASS_ROOT:?path to CATLASS 4de8fe570a}" && pwd -P)
python3 - "$headers" <<'PY'
import hashlib
import sys
from pathlib import Path

base = Path(sys.argv[1])
digest = hashlib.sha256()
for p in sorted((base / "include").rglob("*")):
    if p.is_file():
        digest.update(p.relative_to(base).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
if digest.hexdigest() != "be241d305e0feb35b5ee6994996860960a087e20a0a3fbbe2dd67eb786deebb7":
    raise SystemExit("Expected the CATLASS include tree at 4de8fe570a")
PY
a=$ASCEND_HOME_PATH
for module in w8 small project swiglu chain prompt decode collected join words; do
bisheng -xasc -fPIC -shared -O3 -std=gnu++17 --npu-arch=dav-2201 -DCATLASS_ARCH=2201 \
        -I"$headers/include" -I"$a"/include -I"$a"/pkg_inc -I"$a"/pkg_inc/runtime \
        -I"$a"/asc/include -I"$a"/asc/include/adv_api -I"$a"/asc/include/impl -I"$a"/asc/include/interface \
        -I"$a"/tools/tikcpp/tikcfw -I"$a"/tools/tikcpp/tikcfw/impl -I"$a"/tools/tikcpp/tikcfw/interface \
        -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 \
        -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-dcci-insert-for-scalar=false \
        -Wno-macro-redefined -Wno-ignored-attributes -Wno-unused-value -Wno-unused-command-line-argument \
        "$module.cpp" -L"$a"/lib64 -lascendcl -lruntime -lc_sec -o "$module.new.so"
mv "$module.new.so" "$module.so"
sha256sum "$module.so"
done
bash phase.sh
