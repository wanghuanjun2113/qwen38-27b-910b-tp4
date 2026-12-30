#!/usr/bin/env bash
# Inside the pinned ARM64 image with driver and model mounted read-only. No NPU.
set -euo pipefail
kit=$(cd "$(dirname "$0")/.." && pwd -P)
export MODEL_DIR=${MODEL_DIR:-/weights}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT=$(mktemp -d)
test -s "$MODEL_DIR/tokenizer.json" || { echo "MODEL_DIR lacks tokenizer.json" >&2;exit 1; }
cd "$kit"
echo "Test logs: $OUT"
sha256sum -c qwen38-910b4-tp4-18_tool_calling.tar.gz.sha256
tar -xzf qwen38-910b4-tp4-18_tool_calling.tar.gz -C "$OUT"
cd "$OUT/qwen38_tp4_18_tool_calling"
sha256sum -c --quiet CHECKSUMS
cd candidates/18_tool_calling
sha256sum -c --quiet SHA256SUMS
export PYTHONPATH=$PWD
python3 -B -m unittest discover -s tests
c++ -std=c++17 -O3 tests/sampling.cpp -o "$OUT/reference"
"$OUT/reference"
bash native/build.sh guard-test ../tests/guard.cpp
./build/guard-test
python3 -Bu "$kit/tests/isolation.py"
python3 -Bu "$kit/tests/adversarial.py" --extended >"$OUT/adversarial.jsonl"
tail -1 "$OUT/adversarial.jsonl"
for suite in negative scheduler;do
  python3 -Bu "$kit/tests/regression/$suite.py" >"$OUT/$suite.jsonl"
done
python3 -B - <<'PY'
import json,os
from pathlib import Path
for name,count in [('negative',364),('scheduler',36)]:
    path=Path(os.environ['OUT'])/(name+'.jsonl')
    rows=list(map(json.loads,path.read_text().splitlines()))
    failed=[r for r in rows if not r['ok']]
    if len(rows)!=count or failed:
        raise SystemExit(f'{name}: {len(rows)} rows, {len(failed)} failures')
    print(f'{name} OK ({count})')
PY
