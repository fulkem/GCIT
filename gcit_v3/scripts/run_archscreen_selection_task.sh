#!/usr/bin/env bash
set -euo pipefail
: "${TASK_TSV:?}" "${TASK_ID:?}" "${OBS:?}" "${MANIFEST:?}" "${GCIT_ROOT:?}"
PY=${PYTHON_BIN:-python}
export PYTHONPATH="$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
readarray -t A < <("$PY" - "$TASK_TSV" "$TASK_ID" <<'PY'
import pandas as pd,sys
r=pd.read_csv(sys.argv[1],sep='\t').iloc[int(sys.argv[2])]
for k in ['train_line','val_line','variant','innovation_weight','rank_weight','config_path','out']: print(r[k])
PY
)
"$PY" "$GCIT_ROOT/tools/train_source_fold.py" \
  --observed-gene-table "$OBS" --processed-manifest "$MANIFEST" \
  --train-line "${A[0]}" --val-line "${A[1]}" --variant "${A[2]}" \
  --innovation-weight "${A[3]}" --rank-weight "${A[4]}" --config "${A[5]}" \
  --rewired-root "${REWIRED_ROOT:-}" --device "${DEVICE:-auto}" --out "${A[6]}"
