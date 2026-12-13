#!/usr/bin/env bash
set -euo pipefail
: "${TASK_TSV:?}" "${TASK_ID:?}" "${OBS:?}" "${MANIFEST:?}" "${SELECTION:?}" "${GCIT_ROOT:?}"
PY=${PYTHON_BIN:-python}
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
readarray -t A < <("$PY" - "$TASK_TSV" "$TASK_ID" <<'PY'
import pandas as pd,sys
r=pd.read_csv(sys.argv[1],sep='\t').iloc[int(sys.argv[2])]
for k in ['target_line','variant','seed','config_path','out']: print(r[k])
PY
)
"$PY" "$GCIT_ROOT/tools/refit_two_sources.py" \
  --observed-gene-table "$OBS" --processed-manifest "$MANIFEST" \
  --selection "$SELECTION" --target-line "${A[0]}" --variant "${A[1]}" \
  --seed "${A[2]}" --config "${A[3]}" --rewired-root "${REWIRED_ROOT:-}" \
  --device "${DEVICE:-auto}" --baseline-mode "${BASELINE_MODE:-piecewise}" --out "${A[4]}"
