#!/bin/bash
set -euo pipefail
: "${TASK_TSV:?}" "${WORKER_ID:?}" "${N_WORKERS:?}" "${OBS:?}" "${MANIFEST:?}" "${SELECTION:?}" "${GCIT_ROOT:?}"
export PYTHONPATH="${REPO:+$REPO/src:}$GCIT_ROOT/src:$GCIT_ROOT/tools:${PYTHONPATH:-}"
PY=${PYTHON_BIN:-python}
if [[ ! -s "$SELECTION" ]]; then
  echo "STOP: selection file missing: $SELECTION" >&2
  exit 2
fi
N=$(($(wc -l < "$TASK_TSV")-1))
FAIL_LOG=${FAIL_LOG:-$(dirname "$TASK_TSV")/worker_failures.tsv}
MAX_TASK_ATTEMPTS=${MAX_TASK_ATTEMPTS:-2}
mkdir -p "$(dirname "$FAIL_LOG")"
failed=0
for ((id=WORKER_ID; id<N; id+=N_WORKERS)); do
  OUT=$($PY - "$TASK_TSV" "$id" <<'PY'
import pandas as pd,sys
print(pd.read_csv(sys.argv[1],sep='\t').iloc[int(sys.argv[2])]['out'])
PY
)
  if [[ -f "$OUT/final.pt" && -f "$OUT/predictions.tsv.gz" && -f "$OUT/prediction_meta.json" ]]; then
    "$PY" - "$OUT/prediction_meta.json" "${BASELINE_MODE:-piecewise}" <<'PYMETA'
import json,sys
if json.load(open(sys.argv[1])).get('baseline_mode','piecewise') != sys.argv[2]:
    raise SystemExit('Existing output has different baseline mode; use a new root: '+sys.argv[1])
PYMETA
    echo "SKIP $id $OUT"
    continue
  fi
  ok=0
  for attempt in $(seq 1 "$MAX_TASK_ATTEMPTS"); do
    echo "RUN task=$id attempt=$attempt out=$OUT"
    if TASK_ID=$id bash "$GCIT_ROOT/scripts/run_refit_task.sh"; then
      ok=1; break
    fi
    sleep 5
  done
  if [[ "$ok" -ne 1 ]]; then
    failed=1
    printf '%s\trefit\tworker=%s\ttask=%s\tout=%s\n' "$(date -Is)" "$WORKER_ID" "$id" "$OUT" >> "$FAIL_LOG"
    echo "FAILED task=$id after $MAX_TASK_ATTEMPTS attempts" >&2
  fi
done
exit "$failed"
