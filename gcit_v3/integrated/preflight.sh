#!/usr/bin/env bash
set -euo pipefail
: "${1:?prepared root}" "${2:?new experiment root}"
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/tools:$ROOT/integrated:${PYTHONPATH:-}"
PY=${PYTHON_BIN:-python}
"$PY" integrated/check_fresh.py --prepared "$1" --verify-only
"$PY" -m pytest -q
for T in HCT116 LS174T SW480; do
 D="$1/$T"
 "$PY" tools/build_rewired_scaffolds.py --observed-gene-table "$D/observed.tsv.gz" --processed-manifest "$D/manifest.json" --out-root "$D/rewired"
 "$PY" tools/preflight_inputs.py --observed-gene-table "$D/observed.tsv.gz" --processed-manifest "$D/manifest.json" --rewired-root "$D/rewired"
done
"$PY" integrated/make_tasks.py --prepared "$1" --out "$2"
"$PY" -m pip freeze > "$2/python_packages.txt"
touch "$2/PREFLIGHT_PASS"
