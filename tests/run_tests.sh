#!/usr/bin/env bash
# Run locally. The default mode needs the model metadata, not NPU hardware.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
case "${1:-}" in
  ""|--extended) ;;
  --help|-h) echo "MODEL_DIR=/path/to/model bash tests/run_tests.sh [--extended]"; exit 0 ;;
  *) echo "usage: bash tests/run_tests.sh [--extended]" >&2; exit 2 ;;
esac
export MODEL_DIR="${MODEL_DIR:-/model}"
for file in tokenizer.json chat_template.jinja; do
    [[ -s "$MODEL_DIR/$file" ]] || { echo "Set MODEL_DIR to the directory containing $file" >&2; exit 1; }
done
export MODEL_DIR=$(cd "$MODEL_DIR" && pwd -P)
cd "$root"
python="${PYTHON:-python3}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export OUT=$(mktemp -d)
echo "Test output: $OUT"
"$python" -B -m unittest discover -s tests/unit
"${CXX:-c++}" -std=c++17 -O3 tests/operators/sampling.cpp -o "$OUT/sampling"
"$OUT/sampling"
"${CXX:-c++}" -std=c++17 -O3 tests/operators/controls.cpp -o "$OUT/controls"
"$OUT/controls"
[[ ${1:-} == --extended ]] || exit 0
if [[ -n ${ASCEND_HOME_PATH:-} ]]; then
    bash scripts/build.sh "$OUT" guard-test "$root/tests/operators/guard.cpp"
    "$OUT/lib/guard-test"
else
    echo "CANN unavailable: skipping native guard test"
fi
"$python" -Bu tests/integration/isolation.py
"$python" -Bu tests/integration/adversarial.py --extended > "$OUT/adversarial.jsonl"
tail -1 "$OUT/adversarial.jsonl"
"$python" -Bu tests/integration/reasoning_edges.py > "$OUT/reasoning_edges.jsonl"
tail -1 "$OUT/reasoning_edges.jsonl"
"$python" -Bu tests/integration/reasoning_markdown.py
for suite in negative scheduler; do
    QWENINFER_HOME="$OUT" "$python" -Bu "tests/integration/regression/$suite.py" > "$OUT/$suite.jsonl"
done
"$python" -B - <<'PY'
import json, os
from pathlib import Path
for name, count in [('negative', 364), ('scheduler', 36)]:
    rows = list(map(json.loads, (Path(os.environ["OUT"]) / (name + ".jsonl")).read_text().splitlines()))
    failed = [r for r in rows if not r["ok"]]
    if len(rows) != count or failed:
        raise SystemExit(f"{name}: {len(rows)} rows, {len(failed)} failures")
    print(f"{name} OK ({count})")
PY
