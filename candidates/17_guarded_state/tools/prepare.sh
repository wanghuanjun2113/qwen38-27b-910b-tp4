#!/usr/bin/env bash
# In the image, no device access required.
set -euo pipefail
cd "$(dirname "$0")/.."
export HOME=/cache/home TMPDIR=/cache/tmp XDG_CACHE_HOME=/cache/home
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$TMPDIR"
jobs=()
if [[ ${PACK_ONLY:-0} == 1 ]]; then
    for file in build/{plan,core,resize}.so native/catlass/{w8,small,rendezvous,project,swiglu,chain,prompt,decode,collected,join,words}.so /cache/obj/index; do
        test -s "$file"
    done
else
    bash native/build.sh core.so -shared core.cpp & jobs+=("$!")
    bash native/build.sh plan.so -shared plan.cpp -Lcatlass -Wl,-rpath,/engine/native/catlass -l:rendezvous.so -l:project.so -l:swiglu.so -l:chain.so -l:prompt.so -l:decode.so -l:collected.so -l:join.so -l:words.so & jobs+=("$!")
    bash native/build.sh resize.so & jobs+=("$!")
    python3 ops/compile.py /cache/obj -j 6 & jobs+=("$!")
fi
if [[ ! -e /cache/vision/position.npy ]]; then
    python3 tools/pack_vision.py /model /cache/vision & jobs+=("$!")
fi
if [[ ! -e /cache/images/manifest.json ]]; then
    python3 tools/pack.py /model /cache/images
fi
if [[ ! -d /cache/draft ]]; then python3 tools/draft_pack.py /cache/images /cache/draft; fi
if [[ ! -d /cache/coefficients ]]; then python3 tools/coefficients.py /model /cache/coefficients; fi
for j in "${jobs[@]}"; do wait "$j"; done
