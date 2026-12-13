#!/usr/bin/env bash
set -euo pipefail
source "${GCIT_PROJECT_ENV:?Set GCIT_PROJECT_ENV to your local project.env}"
HERE="$PROJECT/gcit_eval_v1"
export PYTHONPATH="$HERE:$GCIT_ROOT/src:$GCIT_ROOT/tools:$GCIT_ROOT/integrated"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$PROJECT/results/fresh_loco_staged"
PREP="$DATA/prepared_threefold"
EP="$DATA/endpoints_eval_v1"
OUT="${1:?Specify new evaluation output directory}"
cd "$HERE"
test ! -e "$OUT"
"$GCIT_PY_ENV/bin/python" -m extra_audit --root "$ROOT" --prepared "$PREP" --endpoints "$EP" --out "$OUT/audit"
"$GCIT_PY_ENV/bin/python" -m temporal_eval --root "$ROOT" --prepared "$PREP" --out "$OUT/temporal"
"$GCIT_PY_ENV/bin/python" -m compare_methods --temporal "$OUT/temporal" --out "$OUT/methods"
"$GCIT_PY_ENV/bin/python" -m endpoint_eval --root "$ROOT" --prepared "$PREP" --endpoints "$EP" --out "$OUT/endpoint"
echo EVALUATION_PASS
